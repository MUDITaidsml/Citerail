"""Answer from retrieved passages, or refuse when the evidence is too thin.

The default writer quotes sentences from the passages. Groq, Hugging Face, and
Ollama are optional and selected with CITERAIL_LLM. A missing key, or a failed
call, falls back to the quote writer. No paid key is required.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import httpx

from citerail.textutil import content_words, split_sentences, token_recall


@dataclass
class Citation:
    n: int
    chunk_id: str
    doc_id: str
    regulator: str
    title: str
    circular_number: str
    date_text: str
    page: int
    paragraph: int
    source_url: str
    pdf_url: str
    text: str
    score: float

    def as_dict(self) -> dict:
        return {
            "n": self.n,
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "regulator": self.regulator,
            "title": self.title,
            "circular_number": self.circular_number,
            "date_text": self.date_text,
            "page": self.page,
            "paragraph": self.paragraph,
            "source_url": self.source_url,
            "pdf_url": self.pdf_url,
            "text": self.text,
            "score": self.score,
        }


@dataclass
class AnswerResult:
    refused: bool
    answer: str
    citations: list[Citation] = field(default_factory=list)
    closest: list[dict] = field(default_factory=list)
    backend: str = "extractive"
    note: str = ""


REFUSAL_TEXT = (
    "CiteRail cannot answer this from the indexed circulars. "
    "The closest passages do not clear the evidence bar, so they are shown only as context, not as an answer."
)

_SYSTEM = (
    "You are CiteRail. Answer only from the numbered passages. "
    "End every factual sentence with a citation such as [1]. "
    "If the passages do not state the answer, reply with exactly: INSUFFICIENT EVIDENCE. "
    "Do not add facts, figures, dates, or circular numbers that are not in the passages."
)


def _citation(passage: dict, n: int) -> Citation:
    return Citation(
        n=n,
        chunk_id=passage["chunk_id"],
        doc_id=passage["doc_id"],
        regulator=passage["regulator"],
        title=passage["title"],
        circular_number=passage.get("circular_number") or "",
        date_text=passage.get("date_text") or "",
        page=int(passage["page"]),
        paragraph=int(passage["paragraph"]),
        source_url=passage["source_url"],
        pdf_url=passage["pdf_url"],
        text=passage["text"],
        score=float(passage.get("score") or 0.0),
    )


def _stem(token: str) -> str:
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _words(text: str) -> set[str]:
    return {_stem(token) for token in content_words(text)}


def _overlap_needed(question: str) -> int:
    return 2 if len(_words(question)) >= 4 else 1


def extractive_sentences(
    question: str, passages: list[dict], needed: int | None = None
) -> list[tuple[dict, str]]:
    """Pick up to three source sentences that cover the question's content words."""
    if needed is None:
        needed = _overlap_needed(question)
    qwords = _words(question)
    candidates: list[tuple[dict, str, set[str]]] = []
    for passage in passages:
        for sentence in split_sentences(passage["text"]):
            words = _words(sentence)
            if len(words) < 6 or not (words & qwords):
                continue
            candidates.append((passage, sentence, words))
    if not candidates or max(len(words & qwords) for _, _, words in candidates) < needed:
        return []
    uncovered = set(qwords)
    chosen: list[tuple[dict, str]] = []
    seen: list[str] = []
    while len(chosen) < 3 and uncovered:
        best: tuple[int, int, dict, str] | None = None
        for rank, (passage, sentence, words) in enumerate(candidates):
            if any(token_recall(sentence, previous) > 0.82 for previous in seen):
                continue
            gain = len(words & uncovered)
            overlap = len(words & qwords)
            if not chosen and overlap < needed:
                continue
            if gain < 1:
                continue
            # Prefer newly covered words, then the higher-ranked passage.
            score = (gain, -rank)
            if best is None or score > best[:2]:
                best = (gain, -rank, passage, sentence)
        if best is None:
            break
        _, _, passage, sentence = best
        chosen.append((passage, sentence))
        seen.append(sentence)
        uncovered -= _words(sentence)
    chosen.sort(key=lambda item: (passages.index(item[0]), item[0]["text"].find(item[1])))
    return chosen


def compose_extractive(question: str, passages: list[dict], threshold: float) -> AnswerResult:
    closest = passages[:3]
    if not passages or passages[0].get("score", 0.0) < threshold:
        return AnswerResult(True, REFUSAL_TEXT, [], closest, "extractive")
    # Once the top passage clears the bar, later passages may still supply a sentence.
    pool = passages[:4]
    needed = _overlap_needed(question)
    if passages[0].get("score", 0.0) >= min(0.9, threshold + 0.2):
        needed = min(needed, 1)
    picked = extractive_sentences(question, pool, needed)
    if not picked:
        return AnswerResult(True, REFUSAL_TEXT, [], closest, "extractive")
    numbers: dict[str, int] = {}
    citations: list[Citation] = []
    lines = []
    for passage, sentence in picked:
        key = passage["chunk_id"]
        if key not in numbers:
            numbers[key] = len(numbers) + 1
            citations.append(_citation(passage, numbers[key]))
        lines.append(f"{sentence} [{numbers[key]}]")
    return AnswerResult(False, "\n\n".join(lines), citations, closest, "extractive")


def _provider() -> str:
    return os.environ.get("CITERAIL_LLM", "extractive").strip().lower()


def _chat(messages: list[dict]) -> tuple[str, str]:
    """Return (text, backend name). Raises if the selected provider cannot be called."""
    provider = _provider()
    if provider == "groq":
        key = os.environ.get("GROQ_API_KEY", "").strip()
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set")
        payload = {
            "model": os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
            "temperature": 0,
            "messages": messages,
        }
        response = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"], "groq"
    if provider == "huggingface":
        key = os.environ.get("HF_TOKEN", "").strip() or os.environ.get("HUGGING_FACE_HUB_TOKEN", "").strip()
        if not key:
            raise RuntimeError("HF_TOKEN is not set")
        payload = {
            "model": os.environ.get("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
            "temperature": 0,
            "messages": messages,
        }
        response = httpx.post(
            "https://router.huggingface.co/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json=payload,
            timeout=90,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"], "huggingface"
    if provider == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        payload = {
            "model": os.environ.get("OLLAMA_MODEL", "llama3.2"),
            "stream": False,
            "messages": messages,
        }
        response = httpx.post(f"{host}/api/chat", json=payload, timeout=120)
        response.raise_for_status()
        return response.json()["message"]["content"], "ollama"
    raise RuntimeError(f"No remote model configured ({provider})")


def _ground_model_text(text: str, passages: list[dict]) -> AnswerResult | None:
    """Keep only sentences that cite a passage and are lexically supported by it."""
    if "INSUFFICIENT EVIDENCE" in text.upper() and "[" not in text:
        return None
    by_number = {i + 1: passages[i] for i in range(len(passages))}
    import re

    numbers: dict[str, int] = {}
    citations: list[Citation] = []
    lines = []
    for sentence in split_sentences(text):
        marks = [int(n) for n in re.findall(r"\[(\d+)\]", sentence) if int(n) in by_number]
        bare = re.sub(r"\s*\[\d+\]", "", sentence).strip()
        if len(content_words(bare)) < 6 or not marks:
            continue
        passage = by_number[marks[0]]
        if token_recall(bare, passage["text"]) < 0.55:
            continue
        key = passage["chunk_id"]
        if key not in numbers:
            numbers[key] = len(numbers) + 1
            citations.append(_citation(passage, numbers[key]))
        lines.append(f"{bare} [{numbers[key]}]")
    if not lines:
        return None
    return AnswerResult(False, "\n\n".join(lines), citations, passages[:3], _provider())


def answer(question: str, passages: list[dict], threshold: float) -> AnswerResult:
    provider = _provider()
    if provider in {"groq", "huggingface", "ollama"} and passages and passages[0].get("score", 0) >= threshold:
        pool = passages[:4]
        numbered = "\n\n".join(f"[{i}] {p['text']}" for i, p in enumerate(pool, start=1))
        messages = [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": f"Question: {question}\n\nPassages:\n{numbered}"},
        ]
        try:
            text, backend = _chat(messages)
            grounded = _ground_model_text(text, pool)
            if grounded is not None:
                grounded.backend = backend
                grounded.closest = passages[:3]
                return grounded
            fallback = compose_extractive(question, passages, threshold)
            fallback.note = f"{backend} returned text that was not supported by the passages. Quoted the passages instead."
            fallback.backend = "extractive"
            return fallback
        except Exception as exc:
            fallback = compose_extractive(question, passages, threshold)
            fallback.note = f"{provider} was unavailable ({exc.__class__.__name__}). Quoted the passages instead."
            return fallback
    result = compose_extractive(question, passages, threshold)
    if provider not in {"", "extractive"} and not result.note:
        result.note = "The evidence bar was not cleared, so no model call was made."
    return result
