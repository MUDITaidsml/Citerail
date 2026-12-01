from citerail.generate import compose_extractive
from citerail.index_store import reciprocal_rank_fusion
from citerail.metrics import (
    citation_precision,
    faithfulness,
    first_hit_rank,
    hit_at_k,
    mean_reciprocal_rank,
)


def _passage(chunk_id, text, score, page=1):
    return {
        "chunk_id": chunk_id,
        "doc_id": chunk_id.split("-p")[0],
        "regulator": "RBI",
        "title": "Sample circular",
        "circular_number": "RBI/2026-27/1",
        "date_text": "July 1, 2026",
        "page": page,
        "paragraph": 1,
        "source_url": "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=1",
        "pdf_url": "https://rbidocs.rbi.org.in/rdocs/notification/PDFs/SAMPLE.PDF",
        "text": text,
        "score": score,
    }


def test_rrf_prefers_a_document_found_by_both_lists():
    fused = reciprocal_rank_fusion([[0, 1, 2], [1, 3, 0]], k=60)
    assert fused[0] == 0 or fused[0] == 1
    assert fused.index(0) < fused.index(2)
    assert fused.index(1) < fused.index(3)


def test_extractive_answer_quotes_and_cites():
    text = (
        "Special Rupee Vostro Accounts may be funded by inward remittances from overseas banks. "
        "Balances may also move to permitted debt instruments under the relevant directions."
    )
    result = compose_extractive(
        "How may a Special Rupee Vostro Account be funded?",
        [_passage("rbi-srva-p1-c1", text, 0.82)],
        threshold=0.4,
    )
    assert result.refused is False
    assert "[1]" in result.answer
    assert result.citations[0].chunk_id == "rbi-srva-p1-c1"
    assert "inward remittances" in result.answer


def test_low_score_refuses():
    result = compose_extractive(
        "What is the GST rate on gold jewellery?",
        [_passage("rbi-gold-loans-p1-c1", "Supervised entities shall review their gold loan policies.", 0.2)],
        threshold=0.45,
    )
    assert result.refused is True
    assert result.citations == []


def test_known_retrieval_metrics():
    gold = [{"doc_id": "rbi-srva", "page": 2, "passage": "funded by inward remittances"}]
    retrieved = [
        {"doc_id": "rbi-gold-loans", "page": 1, "text": "gold ornaments"},
        {"doc_id": "rbi-srva", "page": 2, "text": "Accounts may be funded by inward remittances from overseas banks."},
    ]
    assert first_hit_rank(retrieved, gold) == 2
    assert hit_at_k([2, None, 1], 1) == 1 / 3
    assert abs(mean_reciprocal_rank([2, None]) - 0.25) < 1e-9
    citations = [
        {"n": 1, "doc_id": "rbi-srva", "page": 2, "text": "Accounts may be funded by inward remittances from overseas banks."},
        {"n": 2, "doc_id": "rbi-gold-loans", "page": 1, "text": "gold ornaments"},
    ]
    assert citation_precision(citations, gold) == 0.5
    answer = "Accounts may be funded by inward remittances from overseas banks. [1]"
    assert faithfulness(answer, citations) == 1.0
    assert faithfulness("This claim is not in the passage at all. [2]", citations) == 0.0
