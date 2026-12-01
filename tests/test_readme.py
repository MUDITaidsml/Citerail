"""The README table has to be the table the eval script actually wrote."""

import json
from pathlib import Path

from citerail.config import RESULTS_PATH, ROOT


def test_readme_contains_the_measured_table():
    results = json.loads(RESULTS_PATH.read_text())
    readme = (ROOT / "README.md").read_text()
    assert results["table_markdown"] in readme
    assert results["llm"] == "extractive"
    assert results["test"]["n"] == 42
