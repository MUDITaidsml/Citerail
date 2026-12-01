"""Turn a circular's extracted pages into page- and paragraph-scoped chunks."""

from __future__ import annotations

import re

from citerail.config import MAX_CHUNK_WORDS, MIN_CHUNK_WORDS
from citerail.textutil import normalize_text, split_sentences

_NOISE_HINTS = (
    "never sends mails",
    "please do not respond",
    "yours faithfully",
    "www.rbi.org.in",
    "www.sebi.gov.in",
)


def _is_noise(line: str) -> bool:
    latin = re.findall(r"[A-Za-z]", line)
    other = re.findall(r"[^\x00-\x7F]", line)
    if len(latin) < 20 or len(other) > len(latin):
        return True
    low = line.lower()
    if any(hint in low for hint in _NOISE_HINTS):
        return True
    if len(latin) < 90 and any(
        key in low for key in ("tel:", "telephone", "e-mail", "email id", "fax no", "fax:")
    ):
        if not any(key in low for key in ("shall", "directed", "circular no", "regulation")):
            return True
    return False


def clean_page(text: str) -> str:
    """Drop letterhead noise and rejoin words split across lines."""
    joined: list[str] = []
    for raw in text.replace("\r", "").split("\n"):
        line = re.sub(r"\s+", " ", raw).strip()
        if not line:
            continue
        if joined and joined[-1].endswith("-") and line[:1].islower():
            joined[-1] = joined[-1] + line
            continue
        joined.append(line)
    kept = [line for line in joined if not _is_noise(line)]
    return normalize_text(" ".join(kept))


def pack_paragraphs(text: str) -> list[str]:
    """Pack sentences into paragraph-sized chunks of roughly 45 to 130 words."""
    sentences = split_sentences(text)
    if not sentences:
        return []
    paragraphs: list[str] = []
    buffer: list[str] = []
    words = 0
    for sentence in sentences:
        count = len(sentence.split())
        if buffer and words + count > MAX_CHUNK_WORDS and words >= MIN_CHUNK_WORDS:
            paragraphs.append(" ".join(buffer))
            buffer = []
            words = 0
        buffer.append(sentence)
        words += count
    if buffer:
        tail = " ".join(buffer)
        if paragraphs and words < MIN_CHUNK_WORDS:
            paragraphs[-1] = f"{paragraphs[-1]} {tail}"
        else:
            paragraphs.append(tail)
    return [normalize_text(part) for part in paragraphs if part.strip()]


def chunk_pages(pages: list[str]) -> list[dict]:
    """Return paragraph records with 1-based page and paragraph indexes."""
    records: list[dict] = []
    for page_number, raw in enumerate(pages, start=1):
        paragraphs = pack_paragraphs(clean_page(raw or ""))
        for paragraph_number, paragraph in enumerate(paragraphs, start=1):
            records.append(
                {
                    "page": page_number,
                    "paragraph": paragraph_number,
                    "text": paragraph,
                }
            )
    return records
