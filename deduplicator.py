
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

import numpy as np
from langchain_mistralai import MistralAIEmbeddings

from agents import ExtractedFact

logger = logging.getLogger(__name__)


_embeddings = MistralAIEmbeddings(model="mistral-embed")

DEDUP_THRESHOLD = float(os.getenv("DEDUP_THRESHOLD", "0.92"))   # tune as needed
EMBED_BATCH     = 32                                              # mistral-embed limit


# Embedding helper
def embed_texts(texts: list[str]) -> np.ndarray:
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch  = texts[i : i + EMBED_BATCH]
        result = _embeddings.embed_documents(batch)   # returns list of lists
        vectors.extend(result)
    arr   = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-9)


# Merged fact
@dataclass
class MergedFact:
    fact: str
    entity: str
    chunk_ids: list[str]                   # all source chunks (for citation)
    source_labels: list[str]

    @property
    def chunk_id(self) -> str:             # compatibility shim for agents.py
        return self.chunk_ids[0]

    @property
    def source_label(self) -> str:
        return self.source_labels[0]

    def to_extracted_fact(self) -> ExtractedFact:
        """Convert back to ExtractedFact with merged citations in chunk_id field."""
        merged_cid = " | ".join(dict.fromkeys(self.chunk_ids))   # dedup, preserve order
        return ExtractedFact(
            fact         = self.fact,
            entity       = self.entity,
            chunk_id     = merged_cid,
            source_label = " | ".join(dict.fromkeys(self.source_labels)),
        )


#  Main dedup function 
def deduplicate_facts(facts: list[ExtractedFact]) -> list[ExtractedFact]:
    """
    1. Embed all facts.
    2. Greedily merge pairs whose cosine similarity ≥ DEDUP_THRESHOLD.
    3. Return a deduplicated list of ExtractedFact (merged chunk_ids joined with |).
    """
    if not facts:
        return []

    texts    = [f.fact for f in facts]
    vectors  = embed_texts(texts)          # shape (N, 1024)

    n        = len(facts)
    merged   = [False] * n                 # True = already absorbed into another cluster
    clusters: list[MergedFact] = []

    for i in range(n):
        if merged[i]:
            continue

        # Cosine similarities against all later facts
        sims = vectors[i] @ vectors[i + 1 :].T   # shape (n-i-1,)

        cluster_chunk_ids    = [facts[i].chunk_id]
        cluster_source_labels = [facts[i].source_label]
        representative_fact  = facts[i].fact      # start with current

        for j_offset, sim in enumerate(sims):
            j = i + 1 + j_offset
            if not merged[j] and sim >= DEDUP_THRESHOLD:
                merged[j] = True
                cluster_chunk_ids.append(facts[j].chunk_id)
                cluster_source_labels.append(facts[j].source_label)
                # Keep the longer / more detailed wording
                if len(facts[j].fact) > len(representative_fact):
                    representative_fact = facts[j].fact

        clusters.append(MergedFact(
            fact          = representative_fact,
            entity        = facts[i].entity,
            chunk_ids     = cluster_chunk_ids,
            source_labels = cluster_source_labels,
        ))

    before = len(facts)
    after  = len(clusters)
    logger.info("Deduplication: %d facts → %d unique (merged %d)", before, after, before - after)

    return [c.to_extracted_fact() for c in clusters]