"""Load the index once and answer a question end to end."""

from __future__ import annotations

import threading

from citerail.config import refusal_threshold
from citerail.generate import AnswerResult, answer
from citerail.index_store import build_bm25, load_faiss
from citerail.ingest import load_chunks
from citerail.retrieve import retrieve

_lock = threading.Lock()
_state: dict | None = None


def get_state() -> dict:
    global _state
    with _lock:
        if _state is None:
            chunks = load_chunks()
            _state = {
                "chunks": chunks,
                "bm25": build_bm25(chunks),
                "faiss": load_faiss(),
            }
        return _state


def ask(question: str, regulator: str | None = "All", top_n: int = 4) -> AnswerResult:
    question = (question or "").strip()
    if not question:
        return answer("", [], refusal_threshold())
    state = get_state()
    del top_n  # display limit is applied by the UI; retrieval stays wide enough for hit@5
    passages = retrieve(
        question,
        state["chunks"],
        state["bm25"],
        state["faiss"],
        regulator=regulator,
        limit=8,
    )
    return answer(question, passages, refusal_threshold())
