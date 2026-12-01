#!/usr/bin/env python3
"""Reproduce the retrieval, citation, and faithfulness numbers.

The refusal threshold is chosen on the dev split only. Reported figures are
the test split. The default answerer quotes source sentences and needs no API key.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from citerail.config import EMBED_MODEL, QUESTIONS_PATH, RERANK_MODEL, RESULTS_PATH, THRESHOLD_PATH
from citerail.generate import answer
from citerail.index_store import build_bm25, load_faiss
from citerail.ingest import load_chunks
from citerail.metrics import (
    citation_precision,
    faithfulness,
    first_hit_rank,
    hit_at_k,
    mean_reciprocal_rank,
    reference_token_recall,
)
from citerail.retrieve import retrieve

CANDIDATE_THRESHOLDS = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75)


def load_questions() -> list[dict]:
    rows = [json.loads(line) for line in QUESTIONS_PATH.read_text().splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"No questions in {QUESTIONS_PATH}")
    return rows


def correct_decision(row: dict, refused: bool) -> bool:
    if row["answerable"]:
        return not refused
    return refused


def evaluate(rows: list[dict], chunks, bm25, faiss_index, threshold: float) -> dict:
    ranks = []
    citation_scores = []
    faith_scores = []
    ref_recalls = []
    answered_answerable = 0
    answerable = 0
    unanswerable = 0
    unanswerable_refused = 0
    answerable_refused = 0
    predictions = []
    for row in rows:
        passages = retrieve(row["question"], chunks, bm25, faiss_index, limit=8)
        result = answer(row["question"], passages, threshold)
        gold = row.get("gold") or []
        if row["answerable"]:
            answerable += 1
            ranks.append(first_hit_rank(passages, gold))
            ref_recalls.append(reference_token_recall(result.answer, row.get("reference_answer", ""), result.refused))
            if result.refused:
                answerable_refused += 1
            else:
                answered_answerable += 1
                precision = citation_precision([c.as_dict() for c in result.citations], gold)
                faith = faithfulness(result.answer, [c.as_dict() for c in result.citations])
                if precision is not None:
                    citation_scores.append(precision)
                if faith is not None:
                    faith_scores.append(faith)
        else:
            unanswerable += 1
            if result.refused:
                unanswerable_refused += 1
        predictions.append(
            {
                "id": row["id"],
                "split": row["split"],
                "answerable": row["answerable"],
                "refused": result.refused,
                "backend": result.backend,
                "hit_rank": first_hit_rank(passages, gold) if row["answerable"] else None,
                "cited": [c.chunk_id for c in result.citations],
                "answer": result.answer,
            }
        )
    def mean(values: list[float]) -> float | None:
        if not values:
            return None
        return sum(values) / len(values)

    return {
        "n": len(rows),
        "answerable": answerable,
        "unanswerable": unanswerable,
        "hit@1": hit_at_k(ranks, 1),
        "hit@3": hit_at_k(ranks, 3),
        "hit@5": hit_at_k(ranks, 5),
        "mrr": mean_reciprocal_rank(ranks),
        "citation_precision": mean(citation_scores),
        "faithfulness": mean(faith_scores),
        "citation_precision_n": len(citation_scores),
        "faithfulness_n": len(faith_scores),
        "abstention_accuracy_unanswerable": (
            unanswerable_refused / unanswerable if unanswerable else None
        ),
        "false_refusal_rate_answerable": (
            answerable_refused / answerable if answerable else None
        ),
        "reference_token_recall": mean(ref_recalls),
        "predictions": predictions,
    }


def choose_threshold(dev_rows, chunks, bm25, faiss_index) -> tuple[float, list[dict]]:
    sweep = []
    best_score = -1
    best_threshold = CANDIDATE_THRESHOLDS[0]
    for threshold in CANDIDATE_THRESHOLDS:
        correct = 0
        for row in dev_rows:
            passages = retrieve(row["question"], chunks, bm25, faiss_index, limit=8)
            result = answer(row["question"], passages, threshold)
            correct += int(correct_decision(row, result.refused))
        sweep.append({"threshold": threshold, "correct": correct, "n": len(dev_rows)})
        # Prefer the higher threshold when the dev score ties, so weak evidence is refused.
        if correct > best_score or (correct == best_score and threshold > best_threshold):
            best_score = correct
            best_threshold = threshold
    return best_threshold, sweep


def fmt(value) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"


def markdown_table(metrics: dict) -> str:
    rows = [
        ("Hit@1", metrics["hit@1"], f"{metrics['answerable']} answerable"),
        ("Hit@3", metrics["hit@3"], f"{metrics['answerable']} answerable"),
        ("Hit@5", metrics["hit@5"], f"{metrics['answerable']} answerable"),
        ("MRR", metrics["mrr"], f"{metrics['answerable']} answerable"),
        ("Citation precision", metrics["citation_precision"], f"{metrics['citation_precision_n']} answered"),
        ("Faithfulness", metrics["faithfulness"], f"{metrics['faithfulness_n']} answered"),
        (
            "Unanswerable abstention",
            metrics["abstention_accuracy_unanswerable"],
            f"{metrics['unanswerable']} unanswerable",
        ),
        (
            "False refusal",
            metrics["false_refusal_rate_answerable"],
            f"{metrics['answerable']} answerable",
        ),
        (
            "Reference token recall",
            metrics["reference_token_recall"],
            f"{metrics['answerable']} answerable, refusals score 0",
        ),
    ]
    lines = ["| Metric | Score | Count |", "| --- | ---: | --- |"]
    for name, value, count in rows:
        lines.append(f"| {name} | {fmt(value)} | {count} |")
    return "\n".join(lines)


def main() -> None:
    questions = load_questions()
    dev = [row for row in questions if row["split"] == "dev"]
    test = [row for row in questions if row["split"] == "test"]
    if len(questions) < 40:
        raise SystemExit(f"Expected at least 40 questions, found {len(questions)}")
    chunks = load_chunks()
    bm25 = build_bm25(chunks)
    faiss_index = load_faiss()
    threshold, sweep = choose_threshold(dev, chunks, bm25, faiss_index)
    THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLD_PATH.write_text(
        json.dumps(
            {
                "threshold": threshold,
                "source": "dev split only",
                "dev_n": len(dev),
                "sweep": sweep,
            },
            indent=2,
        )
        + "\n"
    )
    test_metrics = evaluate(test, chunks, bm25, faiss_index, threshold)
    predictions = test_metrics.pop("predictions")
    table = markdown_table(test_metrics)
    payload = {
        "embed_model": EMBED_MODEL,
        "rerank_model": RERANK_MODEL,
        "llm": "extractive",
        "threshold": threshold,
        "threshold_source": "Selected on the dev split only. Ties keep the higher threshold.",
        "dev_sweep": sweep,
        "test": test_metrics,
        "table_markdown": table,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    pred_path = RESULTS_PATH.with_name("predictions.jsonl")
    with pred_path.open("w") as handle:
        for row in predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Threshold {threshold:.2f} from {len(dev)} dev questions.")
    print(table)
    print(f"Wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
