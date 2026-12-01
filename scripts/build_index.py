#!/usr/bin/env python3
"""Chunk the circulars and build the FAISS index. No API key required."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from citerail.index_store import build_vector_index
from citerail.ingest import ingest


def main() -> None:
    chunks = ingest()
    print(f"Wrote {len(chunks)} chunks from the catalog.")
    build_vector_index(chunks)
    print("FAISS index ready.")


if __name__ == "__main__":
    main()
