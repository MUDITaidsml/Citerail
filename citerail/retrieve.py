"""Hybrid retrieval: BM25 and dense search, fused, then cross-encoded."""

from __future__ import annotations

import math

import numpy as np

from citerail.config import BM25_CANDIDATES, DENSE_CANDIDATES, RERANK_CANDIDATES, RRF_K
from citerail.index_store import bm25_search, dense_search, reciprocal_rank_fusion
from citerail.models import get_reranker


def _sigmoid(value: float) -> float:
    value = float(np.clip(value, -20, 20))
    return 1.0 / (1.0 + math.exp(-value))


def retrieve(
    question: str,
    chunks: list[dict],
    bm25,
    faiss_index,
    regulator: str | None = None,
    limit: int = 8,
) -> list[dict]:
    """Return reranked passages. Each item is a chunk plus a probability score."""
    allowed = None
    if regulator and regulator.upper() != "ALL":
        allowed = {
            i for i, chunk in enumerate(chunks) if chunk["regulator"].upper() == regulator.upper()
        }
        if not allowed:
            return []

    bm25_ids = bm25_search(bm25, question, BM25_CANDIDATES if not allowed else 80)
    dense_ids = dense_search(faiss_index, question, DENSE_CANDIDATES if not allowed else 80)
    if allowed is not None:
        bm25_ids = [i for i in bm25_ids if i in allowed]
        dense_ids = [i for i in dense_ids if i in allowed]
    fused = reciprocal_rank_fusion([bm25_ids[:BM25_CANDIDATES], dense_ids[:DENSE_CANDIDATES]], RRF_K)
    candidates = fused[:RERANK_CANDIDATES]
    if not candidates:
        return []

    pairs = [(question, chunks[i]["text"]) for i in candidates]
    raw_scores = get_reranker().predict(pairs, show_progress_bar=False)
    scored = []
    for idx, raw in zip(candidates, raw_scores):
        passage = dict(chunks[idx])
        passage["score"] = round(_sigmoid(float(raw)), 4)
        scored.append(passage)
    scored.sort(key=lambda item: -item["score"])
    return scored[:limit]
