import json

from citerail.config import CATALOG_PATH, CHUNKS_PATH, MANIFEST_PATH, QUESTIONS_PATH, RAW_DIR
from citerail.textutil import normalize_text


def test_catalog_is_a_fixed_public_set():
    catalog = json.loads(CATALOG_PATH.read_text())
    assert 15 <= len(catalog) <= 30
    ids = [doc["id"] for doc in catalog]
    assert len(ids) == len(set(ids))
    for doc in catalog:
        assert doc["regulator"] in {"RBI", "SEBI"}
        assert doc["source_url"].startswith("https://www.rbi.org.in/") or doc["source_url"].startswith(
            "https://www.sebi.gov.in/"
        )
        assert "rbi.org.in" in doc["pdf_url"] or "sebi.gov.in" in doc["pdf_url"]
        pdf = RAW_DIR / doc["filename"]
        assert pdf.exists()
        assert pdf.read_bytes()[:4] == b"%PDF"


def test_chunks_keep_page_metadata_and_match_the_manifest():
    assert CHUNKS_PATH.exists(), "Run python scripts/build_index.py"
    manifest = {doc["id"]: doc for doc in json.loads(MANIFEST_PATH.read_text())}
    chunks = [json.loads(line) for line in CHUNKS_PATH.read_text().splitlines() if line.strip()]
    assert len(chunks) > len(manifest)
    for chunk in chunks:
        assert chunk["doc_id"] in manifest
        assert chunk["page"] >= 1
        assert chunk["paragraph"] >= 1
        assert len(chunk["text"].split()) >= 12
        assert chunk["source_url"] == manifest[chunk["doc_id"]]["source_url"]


def test_gold_passages_are_copied_from_the_chunks():
    chunks = [json.loads(line) for line in CHUNKS_PATH.read_text().splitlines() if line.strip()]
    by_doc: dict[str, list[dict]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk["doc_id"], []).append(chunk)
    rows = [json.loads(line) for line in QUESTIONS_PATH.read_text().splitlines() if line.strip()]
    assert len(rows) >= 40
    for row in rows:
        if not row["answerable"]:
            assert not row.get("gold")
            continue
        assert row["gold"], row["id"]
        for gold in row["gold"]:
            needle = normalize_text(gold["passage"])
            found = any(
                chunk["page"] == gold["page"] and needle in normalize_text(chunk["text"])
                for chunk in by_doc[gold["doc_id"]]
            )
            assert found, f"{row['id']} passage is not in {gold['doc_id']} page {gold['page']}"
