from __future__ import annotations

import asyncio
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
import re
from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import MistralAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from agents import ( CriticVerdict, ExtractedFact, SynthesisReport,critic_agent, researcher_agent,synthesizer_agent,)
from deduplicator import deduplicate_facts

logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt= "%H:%M:%S",
)
logger = logging.getLogger("orchestrator")


QDRANT_URL     = os.getenv("QDRANT_URL", "").rstrip("/")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTIONS     = ["paulgraham_docs", "langcahin_docs"]   
TOP_K           = 15                               # chunks per collection per query
REPORTS_DIR     = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)

RESEARCHER_CONCURRENCY = 5 # no.of chunks to process in parallel


def retrieve_chunks(query: str, collection_names: list[str]) -> list[dict]:
    """
    Perform similarity search across all specified Qdrant collections.
    Returns a unified list of chunk dicts: {page_content, metadata}.
    """
    embeddings = MistralAIEmbeddings(model="mistral-embed")
    client     = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=30)

    existing = {c.name for c in client.get_collections().collections}

    # Collect (doc, score, collection_name) across all collections first
    all_scored: list[tuple[Any, float, str]] = []

    for col_name in collection_names:
        if col_name not in existing:
            logger.warning("Collection '%s' not found — skipping", col_name)
            continue

        store = QdrantVectorStore(client=client, collection_name=col_name, embedding=embeddings)
        scored_docs = store.similarity_search_with_score(query, k=TOP_K)
        for doc, score in scored_docs:
            all_scored.append((doc, score, col_name))
        if scored_docs:
            best = max(s for _, s, _ in [(d, sc, col_name) for d, sc in scored_docs])
            logger.info("Collection '%s': %d chunks, best score=%.4f", col_name, len(scored_docs), best)

    if not all_scored:
        return []

    # Cross-collection relative filter:
    # Keep a chunk only if its score ≥ (global_best_score - DROP_MARGIN).
    # This naturally drops entire collections that are irrelevant to the query.
    global_best  = max(score for _, score, _ in all_scored)
    DROP_MARGIN  = float(os.getenv("RETRIEVAL_DROP_MARGIN", "0.07"))
    min_score    = global_best - DROP_MARGIN

    results: list[dict] = []
    skipped_by_col: dict[str, int] = {}
    kept_by_col:    dict[str, int] = {}

    for doc, score, col_name in all_scored:
        if score < min_score:
            skipped_by_col[col_name] = skipped_by_col.get(col_name, 0) + 1
        else:
            results.append({"page_content": doc.page_content, "metadata": doc.metadata})
            kept_by_col[col_name] = kept_by_col.get(col_name, 0) + 1

    logger.info(
        "Score filter: global_best=%.4f, min_score=%.4f (margin=%.2f)",
        global_best, min_score, DROP_MARGIN,
    )
    for col_name in collection_names:
        kept    = kept_by_col.get(col_name, 0)
        skipped = skipped_by_col.get(col_name, 0)
        logger.info("  %-25s kept=%d  dropped=%d", col_name, kept, skipped)

    logger.info("Total chunks retrieved: %d", len(results))
    return results


# ── Async task queue for Researcher ──────────────────────────────────────────
async def run_researcher_parallel(chunks: list[dict]) -> list[ExtractedFact]:
    """
    Distribute chunk-level extraction across a bounded asyncio Semaphore so
    we never fire more than RESEARCHER_CONCURRENCY LLM calls simultaneously.
    """
    sem    = asyncio.Semaphore(RESEARCHER_CONCURRENCY)
    all_facts: list[ExtractedFact] = []

    async def _extract_one(chunk: dict) -> list[ExtractedFact]:
        async with sem:
            # researcher_agent accepts a list; wrap the single chunk
            loop = asyncio.get_event_loop()
            # run_in_executor so blocking Mistral SDK call doesn't block the loop
            return await loop.run_in_executor(None, lambda: asyncio.run(researcher_agent([chunk])))

    tasks   = [asyncio.create_task(_extract_one(c)) for c in chunks]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    for res in results:
        if isinstance(res, Exception):
            logger.warning("Researcher task failed: %s", res)
        else:
            all_facts.extend(res)

    return all_facts


# ── Citation engine
def build_citation_index(chunks: list[dict]) -> dict[str, dict]:
    """
    chunk_id → {source_label, source_url, page_content[:200]}
    Appended to the report footer for full traceability.
    """
    index: dict[str, dict] = {}
    for c in chunks:
        meta = c["metadata"]
        cid  = meta.get("chunk_id", "unknown")
        index[cid] = {
            "source_label": meta.get("source_label", "unknown"),
            "source_url"  : meta.get("source_url", meta.get("source", "")),
            "preview"     : c["page_content"][:200].replace("\n", " "),
        }
    return index


def render_citation_appendix(index: dict[str, dict]) -> str:
    lines = ["\n\n---\n## Source Citation Index\n"]
    for cid, info in sorted(index.items()):
        url_str = f"  \n  URL: {info['source_url']}" if info["source_url"] else ""
        lines.append(
            f"**[{cid}]**  \n"
            f"  Source: `{info['source_label']}`{url_str}  \n"
            f"  Preview: _{info['preview']}..._\n"
        )
    return "\n".join(lines)


# ── Main pipeline ─
async def run_pipeline(query: str) -> str:
    """
    Full multi-agent pipeline.  Returns the path to the saved report.
    """
    logger.info("=" * 60)
    logger.info("QUERY: %s", query)
    logger.info("=" * 60)

    # Retrieve 
    logger.info("[1/5] Retrieving chunks from Qdrant…")
    chunks = retrieve_chunks(query, COLLECTIONS)
    chunks = [
    c for c in chunks
    if not re.search(r'!\[Image \d+', c['page_content'])
    and c['page_content'].count('http') < 5   # skip link-heavy noise chunks
]
    if not chunks:
        logger.error("No chunks retrieved — is data loaded? Run download_data.py first.")
        return ""

    #  Researcher (parallel)
    logger.info("[2/5] Researcher agent extracting facts…")
    # Use simpler sequential approach to avoid asyncio.run inside running loop
    facts: list[ExtractedFact] = await researcher_agent(chunks)
    logger.info("  → %d raw facts extracted", len(facts))

    # Deduplicate
    logger.info("[3/5] Deduplicating semantically similar facts…")
    loop         = asyncio.get_event_loop()
    unique_facts = await loop.run_in_executor(None, deduplicate_facts, facts)
    logger.info("  → %d unique facts after dedup", len(unique_facts))

    # Critic 
    logger.info("[4/5] Critic agent verifying facts…")
    verdicts: list[CriticVerdict] = await critic_agent(unique_facts, chunks)

    #  Synthesizer 
    logger.info("[5/5] Synthesizer compiling final report…")
    report: SynthesisReport = await synthesizer_agent(verdicts, topic=query)

    #Citation appendix
    citation_index  = build_citation_index(chunks)
    citation_text   = render_citation_appendix(citation_index)
    full_report_md  = report.raw_markdown + citation_text

    #  Save 
    timestamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_query   = query[:40].replace(" ", "_").replace("/", "-")
    report_path  = REPORTS_DIR / f"report_{timestamp}_{safe_query}.md"
    report_path.write_text(full_report_md, encoding="utf-8")

    logger.info("Report saved → %s", report_path)
    return str(report_path)


# Entry point 
if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "startup ideas and how to find them"
    path  = asyncio.run(run_pipeline(query))
    if path:
        print(f"\n  Report written to: {path}")
        print(Path(path).read_text(encoding="utf-8")[:3000])
        print("…  (truncated — open the file for the full report)")