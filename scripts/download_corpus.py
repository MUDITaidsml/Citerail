#!/usr/bin/env python3
"""Re-download the PDFs named in data/catalog.json.

The files already in data/raw/ were fetched from those URLs. SEBI serves the
PDF directly. RBI's document host sometimes returns a JavaScript challenge
instead of the file; when that happens this script retries through Playwright
and a local Chrome, if both are installed.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from citerail.config import CATALOG_PATH, RAW_DIR

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/pdf,*/*"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def _fetch_with_browser(url: str) -> bytes:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        context = browser.new_context(user_agent=UA)
        page = context.new_page()
        page.goto(url, wait_until="networkidle", timeout=60000)
        response = context.request.get(url, timeout=60000)
        body = response.body()
        browser.close()
        return body


def download_one(url: str) -> bytes:
    body = _fetch(url)
    if body.startswith(b"%PDF"):
        return body
    body = _fetch_with_browser(url)
    if not body.startswith(b"%PDF"):
        raise RuntimeError(f"Did not receive a PDF from {url}")
    return body


def main() -> None:
    catalog = json.loads(CATALOG_PATH.read_text())
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for doc in catalog:
        dest = RAW_DIR / doc["filename"]
        if dest.exists() and dest.stat().st_size > 1000 and dest.read_bytes()[:4] == b"%PDF":
            print(f"keep {dest.name}")
            continue
        print(f"get  {doc['id']}")
        dest.write_bytes(download_one(doc["pdf_url"]))
    print(f"{len(catalog)} circulars in {RAW_DIR}")


if __name__ == "__main__":
    main()
