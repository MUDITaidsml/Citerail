"""Paths and model names. Nothing here requires an API key."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CATALOG_PATH = DATA_DIR / "catalog.json"
MANIFEST_PATH = DATA_DIR / "manifest.json"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
INDEX_DIR = DATA_DIR / "index"
FAISS_PATH = INDEX_DIR / "vectors.faiss"
INDEX_META_PATH = INDEX_DIR / "meta.json"
THRESHOLD_PATH = INDEX_DIR / "threshold.json"
QUESTIONS_PATH = ROOT / "eval" / "questions.jsonl"
RESULTS_PATH = ROOT / "eval" / "results.json"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

BM25_CANDIDATES = 40
DENSE_CANDIDATES = 40
RERANK_CANDIDATES = 20
RRF_K = 60

# Used only when data/index/threshold.json is absent.
DEFAULT_REFUSAL_THRESHOLD = 0.45

# A sentence is treated as supported by its citation when this share of its
# content tokens appears in the cited passage. Lexical, so it needs no LLM.
SUPPORT_TOKEN_RECALL = 0.75

MAX_CHUNK_WORDS = 130
MIN_CHUNK_WORDS = 45


def refusal_threshold() -> float:
    override = os.environ.get("CITERAIL_REFUSAL_THRESHOLD")
    if override:
        return float(override)
    if THRESHOLD_PATH.exists():
        import json

        payload = json.loads(THRESHOLD_PATH.read_text())
        return float(payload["threshold"])
    return DEFAULT_REFUSAL_THRESHOLD
