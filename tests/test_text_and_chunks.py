from citerail.chunking import chunk_pages, clean_page
from citerail.textutil import find_circular_number, find_date, token_recall, tokenize


def test_noise_lines_are_dropped_and_hyphens_rejoin():
    raw = "\n".join(
        [
            "िहंदी आसान है",
            "Caution: RBI never sends mails, SMSs or makes calls asking for personal information.",
            "The penal charges shall not be levied in the form of penal",
            "interest that is added to the contracted rate.",
            "non-",
            "individual borrowers remain covered.",
        ]
    )
    cleaned = clean_page(raw)
    assert "never sends mails" not in cleaned
    assert "penal interest" in cleaned
    assert "non-individual borrowers" in cleaned


def test_chunks_keep_page_and_paragraph_numbers():
    page = " ".join([f"Sentence number {i} sets a duty that banks shall follow carefully." for i in range(12)])
    records = chunk_pages([page, "A short second page that still states a separate duty for banks."])
    assert records[0]["page"] == 1
    assert records[0]["paragraph"] == 1
    assert any(record["page"] == 2 for record in records)
    assert all(record["text"] for record in records)


def test_dates_and_circular_numbers():
    text = "RBI/2026-27/203 A.P. (DIR Series) Circular No.19 July 17, 2026"
    assert find_date(text) == ("2026-07-17", "July 17, 2026")
    assert find_circular_number(text, "RBI") == "RBI/2026-27/203"
    sebi = "SEBI/HO/AFD/AFD-PoD-1/P/CIR/2026/12 November 3, 2026"
    assert find_circular_number(sebi, "SEBI").startswith("SEBI/HO/")
    wrapped = "HO/(561)2026-MRD-POD2/ I/25177/2026 November 05, 2026"
    assert find_circular_number(wrapped, "SEBI") == "HO/(561)2026-MRD-POD2/I/25177/2026"
    plain = "HO/38/14/(25)2026-MIRSD-POD3                    November 25, 2026"
    assert find_circular_number(plain, "SEBI") == "HO/38/14/(25)2026-MIRSD-POD3"


def test_token_recall_of_a_quote():
    passage = "SRVA may be funded by inward remittances or transfer from other repatriable INR accounts."
    assert token_recall(passage, passage) == 1
    assert tokenize("the shall") == []
