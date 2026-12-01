"""Token and sentence helpers shared by retrieval, answering, and eval."""

from __future__ import annotations

import re

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "by", "with",
    "from", "as", "at", "is", "are", "was", "were", "be", "been", "being", "it",
    "its", "this", "that", "these", "those", "if", "then", "than", "into",
    "over", "under", "such", "any", "all", "may", "can", "will", "would",
    "should", "has", "have", "had", "do", "does", "did", "their", "there",
    "here", "which", "who", "whom", "what", "when", "where", "how", "why",
    "about", "above", "after", "before", "between", "within", "without",
    "also", "other", "per", "via", "upon", "please", "kindly", "sir", "madam",
    "dear", "yours", "faithfully", "shall", "must", "been",
}

_MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|"
    "November|December"
)
DATE_RE = re.compile(rf"\b({_MONTHS})\s+(\d{{1,2}}),?\s+(\d{{4}})\b")
RBI_NUM_RE = re.compile(r"\bRBI/[A-Za-z0-9./()-]{3,60}/\d{1,4}\b")
SEBI_NUM_RE = re.compile(r"\bSEBI/[A-Za-z0-9./()-]{6,90}\b")
FEMA_NUM_RE = re.compile(r"\bFEMA\s+\d+[A-Z0-9()/.-]*")


def normalize_text(text: str) -> str:
    """Collapse whitespace and tidy punctuation that PDF extractors split apart."""
    text = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u00a0", " ")
        .replace("\u200b", "")
    )
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    text = normalize_text(text).lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    return [tok for tok in tokens if tok not in STOPWORDS and not (len(tok) == 1 and tok.isalpha())]


def content_words(text: str) -> set[str]:
    return set(tokenize(text))


def token_recall(needle: str, haystack: str) -> float:
    needed = tokenize(needle)
    if not needed:
        return 0.0
    have = set(tokenize(haystack))
    return sum(1 for tok in needed if tok in have) / len(needed)


def token_f1(left: str, right: str) -> float:
    a = tokenize(left)
    b = set(tokenize(right))
    if not a or not b:
        return 0.0
    overlap = sum(1 for tok in a if tok in b)
    if overlap == 0:
        return 0.0
    precision = overlap / len(a)
    recall = overlap / len(b)
    return 2 * precision * recall / (precision + recall)


def split_sentences(text: str) -> list[str]:
    text = normalize_text(text)
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])", text)
    return [part.strip() for part in parts if part.strip()]


def find_date(text: str) -> tuple[str, str]:
    """Return (iso date, original phrase). Empty strings when none is present."""
    match = DATE_RE.search(text)
    if not match:
        return "", ""
    month_name, day, year = match.group(1), int(match.group(2)), int(match.group(3))
    months = {
        "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
        "July": 7, "August": 8, "September": 9, "October": 10, "November": 11,
        "December": 12,
    }
    iso = f"{year:04d}-{months[month_name]:02d}-{day:02d}"
    return iso, f"{month_name} {day}, {year}"


def find_circular_number(text: str, regulator: str) -> str:
    if regulator == "RBI":
        match = RBI_NUM_RE.search(text)
        if match:
            return match.group(0).rstrip(".,;")
        fema = FEMA_NUM_RE.search(text)
        return fema.group(0).rstrip(".,;") if fema else ""
    # 2026 SEBI circulars put an HO/ reference on the first page. A SEBI/HO
    # string later in the text is often a citation of an older master circular.
    head = text[:900]
    modern = re.search(
        r"(?<!SEBI/)(?<![A-Za-z0-9])HO/[A-Za-z0-9./()_-]{4,80}(?:\s+(?=[A-Z0-9/]*\d)[A-Z0-9][A-Za-z0-9/()_-]*)?",
        head,
    )
    if modern:
        return re.sub(r"\s+", "", modern.group(0)).rstrip(".,;")
    classic = SEBI_NUM_RE.search(head) or SEBI_NUM_RE.search(text)
    return classic.group(0).rstrip(".,;") if classic else ""
