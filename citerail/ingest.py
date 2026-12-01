"""Read the fixed circular catalog and write chunks with page metadata."""

from __future__ import annotations

import json
from io import BytesIO

from pypdf import PdfReader

from citerail.chunking import chunk_pages
from citerail.config import CATALOG_PATH, CHUNKS_PATH, MANIFEST_PATH, RAW_DIR
from citerail.textutil import find_circular_number, find_date, normalize_text


def load_catalog() -> list[dict]:
    return json.loads(CATALOG_PATH.read_text())


def read_pdf(path) -> list[str]:
    reader = PdfReader(BytesIO(path.read_bytes()))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return pages


def cover_fields(pages: list[str], regulator: str) -> dict:
    cover = normalize_text(" ".join(pages[:2]))
    iso, printed = find_date(cover)
    return {
        "circular_number": find_circular_number(cover, regulator),
        "date": iso,
        "date_text": printed,
        "pages": len(pages),
    }


def ingest() -> list[dict]:
    """Chunk every catalogued PDF. Writes manifest.json and chunks.jsonl."""
    catalog = load_catalog()
    manifest = []
    chunks = []
    for doc in catalog:
        path = RAW_DIR / doc["filename"]
        if not path.exists():
            raise FileNotFoundError(f"Missing circular PDF: {path}")
        pages = read_pdf(path)
        meta = cover_fields(pages, doc["regulator"])
        record = {
            "id": doc["id"],
            "regulator": doc["regulator"],
            "title": doc["title"],
            "source_url": doc["source_url"],
            "pdf_url": doc["pdf_url"],
            "filename": doc["filename"],
            **meta,
        }
        manifest.append(record)
        for piece in chunk_pages(pages):
            if len(piece["text"].split()) < 12:
                continue
            chunk_id = f"{doc['id']}-p{piece['page']}-c{piece['paragraph']}"
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc["id"],
                    "regulator": record["regulator"],
                    "title": record["title"],
                    "circular_number": record["circular_number"],
                    "date": record["date"],
                    "date_text": record["date_text"],
                    "source_url": record["source_url"],
                    "pdf_url": record["pdf_url"],
                    "page": piece["page"],
                    "paragraph": piece["paragraph"],
                    "text": piece["text"],
                }
            )
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    with CHUNKS_PATH.open("w") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    return chunks


def load_chunks() -> list[dict]:
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError("chunks.jsonl is missing. Run scripts/build_index.py.")
    return [json.loads(line) for line in CHUNKS_PATH.read_text().splitlines() if line.strip()]


def load_manifest() -> list[dict]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError("manifest.json is missing. Run scripts/build_index.py.")
    return json.loads(MANIFEST_PATH.read_text())
