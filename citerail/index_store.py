"""BM25 over chunk text plus a FAISS inner-product index of MiniLM vectors."""

from __future__ import annotations

import json

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from citerail.config import FAISS_PATH, INDEX_DIR, INDEX_META_PATH, EMBED_MODEL
from citerail.models import get_embedder
from citerail.textutil import tokenize


def build_vector_index(chunks: list[dict]) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    embedder = get_embedder()
    texts = [chunk["text"] for chunk in chunks]
    vectors = embedder.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(FAISS_PATH))
    INDEX_META_PATH.write_text(
        json.dumps(
            {
                "embed_model": EMBED_MODEL,
                "dim": int(vectors.shape[1]),
                "count": int(vectors.shape[0]),
            },
            indent=2,
        )
        + "\n"
    )


def load_faiss():
    if not FAISS_PATH.exists():
        raise FileNotFoundError("FAISS index is missing. Run scripts/build_index.py.")
    return faiss.read_index(str(FAISS_PATH))


def build_bm25(chunks: list[dict]) -> BM25Okapi:
    tokenized = [tokenize(chunk["text"]) or ["empty"] for chunk in chunks]
    return BM25Okapi(tokenized)


def bm25_search(bm25: BM25Okapi, question: str, k: int) -> list[int]:
    tokens = tokenize(question)
    if not tokens:
        return []
    scores = bm25.get_scores(tokens)
    order = np.argsort(-scores)
    ranked = []
    for idx in order:
        if scores[idx] <= 0:
            break
        ranked.append(int(idx))
        if len(ranked) >= k:
            break
    return ranked


def dense_search(index, question: str, k: int) -> list[int]:
    embedder = get_embedder()
    vector = embedder.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    vector = np.asarray(vector, dtype="float32")
    k = min(k, index.ntotal)
    _scores, idxs = index.search(vector, k)
    return [int(i) for i in idxs[0] if i >= 0]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return [idx for idx, _score in sorted(scores.items(), key=lambda item: -item[1])]
