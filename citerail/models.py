"""Lazy loaders for the embedding and reranker models."""

from __future__ import annotations

from sentence_transformers import CrossEncoder, SentenceTransformer

from citerail.config import EMBED_MODEL, RERANK_MODEL

_embedder: SentenceTransformer | None = None
_reranker: CrossEncoder | None = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker
