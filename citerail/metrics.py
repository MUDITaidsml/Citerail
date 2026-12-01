"""Retrieval and citation metrics. All of them are lexical and run offline."""

from __future__ import annotations

from citerail.config import SUPPORT_TOKEN_RECALL
from citerail.textutil import normalize_text, token_recall


def passage_supports(gold_passage: str, chunk_text: str) -> bool:
    needle = normalize_text(gold_passage)
    hay = normalize_text(chunk_text)
    if needle and needle in hay:
        return True
    return token_recall(gold_passage, chunk_text) >= 0.75


def is_relevant(chunk: dict, gold: list[dict]) -> bool:
    for item in gold:
        if chunk.get("doc_id") != item.get("doc_id"):
            continue
        if item.get("page") and int(chunk.get("page", -1)) != int(item["page"]):
            if not passage_supports(item.get("passage", ""), chunk.get("text", "")):
                continue
        if passage_supports(item.get("passage", ""), chunk.get("text", "")):
            return True
    return False


def first_hit_rank(retrieved: list[dict], gold: list[dict]) -> int | None:
    for rank, chunk in enumerate(retrieved, start=1):
        if is_relevant(chunk, gold):
            return rank
    return None


def hit_at_k(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum(1 for rank in ranks if rank is not None and rank <= k) / len(ranks)


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    if not ranks:
        return 0.0
    return sum(0.0 if rank is None else 1.0 / rank for rank in ranks) / len(ranks)


def citation_precision(citations: list[dict], gold: list[dict]) -> float | None:
    """Fraction of cited chunks that contain a gold passage. None when nothing was cited."""
    if not citations:
        return None
    hits = sum(1 for citation in citations if is_relevant(citation, gold))
    return hits / len(citations)


def sentence_supported(sentence: str, cited_text: str) -> bool:
    return token_recall(sentence, cited_text) >= SUPPORT_TOKEN_RECALL


def faithfulness(answer: str, citations: list[dict]) -> float | None:
    """Mean share of answer sentences supported by the passage they cite.

    Returns None when the answer was a refusal or has no citable sentences.
    """
    import re

    if not answer or not citations:
        return None
    by_n = {int(item["n"]): item for item in citations}
    scores = []
    for sentence in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z])", answer):
        marks = [int(n) for n in re.findall(r"\[(\d+)\]", sentence)]
        bare = re.sub(r"\s*\[\d+\]", "", sentence).strip()
        if len(bare.split()) < 6 or not marks:
            continue
        cited = by_n.get(marks[0])
        if cited is None:
            scores.append(0.0)
            continue
        scores.append(1.0 if sentence_supported(bare, cited.get("text", "")) else 0.0)
    if not scores:
        return None
    return sum(scores) / len(scores)


def reference_token_recall(answer: str, reference: str, refused: bool) -> float:
    if refused or not answer:
        return 0.0
    return token_recall(reference, answer)
