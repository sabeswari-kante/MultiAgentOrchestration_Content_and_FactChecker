

from __future__ import annotations
import os
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any


from cache import cached_llm_call, get_cache, make_cache_key

logger = logging.getLogger(__name__)

from langchain_mistralai.chat_models import ChatMistralAI
from langchain_core.messages import SystemMessage, HumanMessage

MODEL = "mistral-small-latest"
_llm = ChatMistralAI(model=MODEL, temperature=0.1)


# Data models 
@dataclass
class ExtractedFact:
    fact: str
    entity: str                         # primary entity the fact concerns
    chunk_id: str                       # where it came from
    source_label: str


@dataclass
class CriticVerdict:
    fact: str
    status: str                         # "verified" | "contradicted" | "unverified"
    note: str                           # critic's explanation
    chunk_id: str
    source_label: str


@dataclass
class SynthesisReport:
    title: str
    executive_summary: str
    sections: list[dict[str, Any]]      # [{heading, body, citations:[chunk_id]}]
    contradictions: list[str]
    unverified_claims: list[str]
    raw_markdown: str                   # final rendered output


#  Shared helper
def _chat(system: str, user: str, role_tag: str) -> str:
    cache     = get_cache()
    cache_key = make_cache_key(role_tag, system, user, MODEL)

    def _call() -> str:
        messages = [
            SystemMessage(content=system),
            HumanMessage(content=user),
        ]
        resp = _llm.invoke(messages)
        return resp.content

    return cached_llm_call(cache, cache_key, _call)


def _parse_json_block(text: str) -> Any:
    """Strip markdown fences then parse JSON."""
    clean = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
    return json.loads(clean)


#  Agent 1 · Researcher - the retriver checker
RESEARCHER_SYSTEM = """You are a precise information extractor.
Given a text chunk and its metadata, extract every distinct factual claim.
Return ONLY a JSON array (no prose, no markdown fences) where each element is:
{
  "fact": "<one-sentence factual claim>",
  "entity": "<primary subject / entity>",
  "chunk_id": "<chunk_id from metadata>",
  "source_label": "<source_label from metadata>"
}
If the chunk contains no meaningful facts return an empty array [].
"""


async def researcher_agent(chunks: list[dict]) -> list[ExtractedFact]:
    """
    chunks: list of {"page_content": str, "metadata": {chunk_id, source_label, ...}}
    Returns a flat list of ExtractedFact across all chunks.
    """
    all_facts: list[ExtractedFact] = []

    for chunk in chunks:
        content  = chunk["page_content"]
        meta     = chunk["metadata"]
        chunk_id = meta.get("chunk_id", "unknown")
        label    = meta.get("source_label", "unknown")

        user_msg = (
            f"Chunk ID   : {chunk_id}\n"
            f"Source     : {label}\n"
            f"---\n{content}"
        )

        try:
            raw  = _chat(RESEARCHER_SYSTEM, user_msg, role_tag="researcher")
            data = _parse_json_block(raw)
            for item in data:
                all_facts.append(ExtractedFact(
                    fact         = item.get("fact", ""),
                    entity       = item.get("entity", ""),
                    chunk_id     = item.get("chunk_id", chunk_id),
                    source_label = item.get("source_label", label),
                ))
        except Exception as exc:
            logger.warning("Researcher failed on chunk %s: %s", chunk_id, exc)

    logger.info("Researcher extracted %d facts", len(all_facts))
    return all_facts


# Agent 2 · Critic 
CRITIC_SYSTEM = """You are a rigorous fact-checker.
You receive:
  1. A list of extracted facts (with chunk IDs).
  2. The original source texts those chunks came from.

For each fact decide:
  • "verified"     — supported by the source text
  • "contradicted" — the source text says something different
  • "unverified"   — cannot be confirmed from the provided source text

Return ONLY a JSON array (no prose, no fences):
[
  {
    "fact": "<original fact>",
    "status": "verified|contradicted|unverified",
    "note": "<brief reason, max 2 sentences>",
    "chunk_id": "<chunk_id>",
    "source_label": "<source_label>"
  }
]
"""


async def critic_agent(
    facts: list[ExtractedFact],
    chunks: list[dict],
) -> list[CriticVerdict]:
    """
    Verifies each fact against the raw source chunks.
    Processes facts in batches of 10 to keep prompts manageable.
    """
    # Build a quick lookup: chunk_id → page_content
    # Also index every individual ID within merged "id1 | id2 | id3" keys
    source_map: dict[str, str] = {}
    for c in chunks:
        cid = c["metadata"].get("chunk_id", "")
        source_map[cid] = c["page_content"]
        for part in cid.split(" | "):
            part = part.strip()
            if part:
                source_map[part] = c["page_content"]

    verdicts: list[CriticVerdict] = []
    batch_size = 10

    for i in range(0, len(facts), batch_size):
        batch = facts[i : i + batch_size]

        facts_json   = json.dumps([f.__dict__ for f in batch], indent=2)

        def _get_source(chunk_id: str) -> str:
            """Try the full merged ID first, then each individual part."""
            if chunk_id in source_map:
                return source_map[chunk_id]
            for part in chunk_id.split(" | "):
                part = part.strip()
                if part in source_map:
                    return source_map[part]
            return "(source not found)"

        sources_text = "\n\n---\n\n".join(
            f"[{f.chunk_id}]\n{_get_source(f.chunk_id)}"
            for f in batch
        )
        user_msg = f"FACTS:\n{facts_json}\n\nSOURCE TEXTS:\n{sources_text}"

        try:
            raw  = _chat(CRITIC_SYSTEM, user_msg, role_tag="critic")
            data = _parse_json_block(raw)
            for item in data:
                verdicts.append(CriticVerdict(
                    fact         = item.get("fact", ""),
                    status       = item.get("status", "unverified"),
                    note         = item.get("note", ""),
                    chunk_id     = item.get("chunk_id", ""),
                    source_label = item.get("source_label", ""),
                ))
        except Exception as exc:
            logger.warning("Critic failed on batch %d: %s", i // batch_size, exc)

    verified   = sum(1 for v in verdicts if v.status == "verified")
    contradicted = sum(1 for v in verdicts if v.status == "contradicted")
    unverified = sum(1 for v in verdicts if v.status == "unverified")
    logger.info(
        "Critic verdicts — verified:%d  contradicted:%d  unverified:%d",
        verified, contradicted, unverified,
    )
    return verdicts


#  Agent 3 · Synthesizer 
SYNTHESIZER_SYSTEM = """You are a senior technical writer.
You receive verified facts (with source citations) and must produce a
structured markdown report.

Rules:
1. Primarily use facts with status "verified" — cite them as [chunk_id].
2. Also include facts with status "unverified" in the relevant sections,
   appending a *(⚠ unverified)* label after the citation so the reader
   knows the claim could not be confirmed from the retrieved source text.
   Do NOT silently discard unverified facts — they may still be useful.
3. Group related facts under thematic headings.
4. After each claim, append a citation like [chunk_id].
5. Finish with two sections:
   ## ⚠ Contradicted Claims
   ## ❓ Unverified Claims
6. Return ONLY the markdown (no JSON wrapper, no preamble).
"""


async def synthesizer_agent(
    verdicts: list[CriticVerdict],
    topic: str,
) -> SynthesisReport:
    """
    Compiles a structured markdown report from critic-verified facts.
    """
    verified     = [v for v in verdicts if v.status == "verified"]
    contradicted = [v for v in verdicts if v.status == "contradicted"]
    unverified   = [v for v in verdicts if v.status == "unverified"]

    verified_json = json.dumps(
        [v.__dict__ for v in verified], indent=2
    )
    unverified_json = json.dumps(
        [v.__dict__ for v in unverified], indent=2
    )
    contradicted_list = "\n".join(
        f"- {v.fact}  *(note: {v.note})*  [{v.chunk_id}]"
        for v in contradicted
    ) or "None."

    user_msg = (
        f"TOPIC: {topic}\n\n"
        f"VERIFIED FACTS (JSON):\n{verified_json}\n\n"
        f"UNVERIFIED FACTS (JSON — include these with ⚠ unverified label):\n{unverified_json}\n\n"
        f"CONTRADICTED CLAIMS:\n{contradicted_list}"
    )

    raw_markdown = _chat(SYNTHESIZER_SYSTEM, user_msg, role_tag="synthesizer")

    # Pull the heading for the title (first # line)
    title_match = re.search(r"^#\s+(.+)$", raw_markdown, re.MULTILINE)
    title       = title_match.group(1) if title_match else topic

    # Extract executive summary (first paragraph after title)
    paragraphs  = [p.strip() for p in raw_markdown.split("\n\n") if p.strip()]
    exec_summary = paragraphs[1] if len(paragraphs) > 1 else ""

    return SynthesisReport(
        title             = title,
        executive_summary = exec_summary,
        sections          = [],           # orchestrator can parse further if needed
        contradictions    = [v.fact for v in contradicted],
        unverified_claims = [v.fact for v in unverified],
        raw_markdown      = raw_markdown,
    )