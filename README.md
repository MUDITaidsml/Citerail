---
title: CiteRail
emoji: 📎
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
python_version: "3.12"
pinned: false
license: mit
---

# CiteRail

CiteRail answers questions from a fixed set of public Reserve Bank of India and Securities and Exchange Board of India circulars, and it attaches every sentence to the circular, page, and passage it came from. If the indexed text does not support an answer, it refuses.

Built by [Mudit Sajal](https://github.com/MUDITaidsml) in Bengaluru.

Live demo: [huggingface.co/spaces/Mudit08/citerail](https://huggingface.co/spaces/Mudit08/citerail)

This is not legal advice. The corpus is a snapshot of 30 circulars, not the full body of Indian financial regulation, and it is not updated when a circular is amended.

## Problem

Regulatory answers are easy to invent and hard to check. A useful assistant for this material has to show the page it used, and it has to stay silent when the page is not there. CiteRail is a small workbench for that behavior: hybrid search over real circular PDFs, a reranker, inline citations, and an evidence bar that produces a refusal instead of a guess.

## Corpus

Thirty PDFs, fourteen from RBI and sixteen from SEBI. Each row in [`data/catalog.json`](data/catalog.json) records the official circular page and the PDF URL on `rbi.org.in`, `rbidocs.rbi.org.in`, or `sebi.gov.in`. [`data/manifest.json`](data/manifest.json) adds the circular number, date, and page count read from the file. The PDFs are in [`data/raw/`](data/raw/).

`scripts/download_corpus.py` can fetch them again. SEBI serves the file directly. RBI's document host sometimes returns a JavaScript challenge; the script then retries with Playwright and a local Chrome if those are installed.

## Architecture

```mermaid
flowchart LR
  pdf[30 public PDFs] --> clean[Drop letterhead and rejoin lines]
  clean --> chunks[Page and paragraph chunks]
  chunks --> bm25[BM25]
  chunks --> faiss[MiniLM vectors in FAISS]
  q[Question] --> bm25
  q --> faiss
  bm25 --> rrf[Reciprocal rank fusion]
  faiss --> rrf
  rrf --> rerank[Cross-encoder reranker]
  rerank --> gate{Top score at or above the evidence bar?}
  gate -->|no| refuse[Refusal, with the closest passages labeled as context]
  gate -->|yes| quote[Quote up to three source sentences]
  quote --> cite[Inline citations to circular, page, and passage]
```

The optional language-model path uses the same gate. Groq, the Hugging Face inference router, or a local Ollama server can rewrite the answer, and any sentence that is not supported by the passage it cites is dropped. With no key set, that path is never called.

## What it looks like

The opening screen, a cited answer, and a refusal:

![CiteRail ready for a question](docs/screenshots/home.png)

![An answer with two citations into the SRVA circular](docs/screenshots/answer.png)

![A refusal when the circulars do not state a GST rate](docs/screenshots/refusal.png)

The layout stacks on a narrow screen: ![CiteRail on a phone-width viewport](docs/screenshots/mobile.png)

## Evaluation

Fifty questions are in [`eval/questions.jsonl`](eval/questions.jsonl). Forty are answerable and name the source passage, copied from a chunk. Ten are about topics the corpus does not cover, and they have no gold passage. Eight questions are the dev split and are used only to choose the refusal threshold. The table is the other forty-two.

`scripts/run_eval.py` prints this table and writes [`eval/results.json`](eval/results.json). The run below used the extractive writer, `sentence-transformers/all-MiniLM-L6-v2`, and `cross-encoder/ms-marco-MiniLM-L-6-v2`. No API key was set.

| Metric | Score | Count |
| --- | ---: | --- |
| Hit@1 | 0.667 | 36 answerable |
| Hit@3 | 0.833 | 36 answerable |
| Hit@5 | 0.861 | 36 answerable |
| MRR | 0.762 | 36 answerable |
| Citation precision | 0.460 | 33 answered |
| Faithfulness | 1.000 | 33 answered |
| Unanswerable abstention | 1.000 | 6 unanswerable |
| False refusal | 0.083 | 36 answerable |
| Reference token recall | 0.590 | 36 answerable, refusals score 0 |

How the scores are defined:

- **Hit@k and MRR** use the reranked list on answerable questions. A hit is a chunk from the gold circular whose text contains the labeled passage.
- **Citation precision** is the share of cited chunks that contain a labeled passage. It is averaged over the 33 answerable questions the system agreed to answer. Three answerable questions were refused, so they are not in this average.
- **Faithfulness** is the share of answer sentences whose content tokens are at least 75 percent contained in the passage cited for that sentence. The default writer quotes those sentences, so this score is high by construction. It does not mean the citation was the labeled passage. Citation precision is the number that shows that.
- **Unanswerable abstention** is the share of the six out-of-corpus test questions that were refused. All six were.
- **False refusal** is the share of answerable test questions that were refused: 0.083, which is 3 of 36.
- **Reference token recall** is how much of the short reference answer appears in the system answer. A refusal scores 0.

The dev sweep scored 8 out of 8 at every candidate threshold from 0.25 to 0.75. The rule written before the test run keeps the higher threshold on a tie, so the evidence bar is 0.75. That choice is stored in [`data/index/threshold.json`](data/index/threshold.json) with the sweep. The dev questions were too easy to separate the thresholds, and the conservative bar is a reason the test set has three false refusals.

Per-question outputs are in [`eval/predictions.jsonl`](eval/predictions.jsonl).

## Run it locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_eval.py
pytest
python app.py
```

The app listens on [http://127.0.0.1:8741](http://127.0.0.1:8741) unless `PORT` is set. The first launch downloads the two small models from Hugging Face. Retrieval, the quote writer, the eval, and the tests do not need a paid key.

The FAISS index and the chunks are already in the repo. Rebuild them with `python scripts/build_index.py` after you change the corpus or the chunker.

To call a model instead of quoting:

```bash
export CITERAIL_LLM=groq
export GROQ_API_KEY=...
# or CITERAIL_LLM=huggingface and HF_TOKEN
# or CITERAIL_LLM=ollama with Ollama already running
python app.py
```

Variable names are listed in [`.env.example`](.env.example). If the call fails, or the model's sentences are not supported by the passages, CiteRail quotes the passages instead and says so.

## Design decisions

- **A closed corpus.** The questions a recruiter will ask should be checkable against files in the repo. There is no web search at answer time.
- **Page and paragraph chunks.** Each chunk records the PDF page and its position on that page. Letterhead, the standard fraud-caution line, and lines that are mostly not Latin text are dropped before chunking, because they drown out the rule.
- **Hybrid search, then a reranker.** BM25 catches circular numbers, dates, and amounts. MiniLM embeddings catch paraphrases. Reciprocal rank fusion merges the two lists, and a cross-encoder reranks the top 20.
- **Quote by default.** A free API is a poor dependency for a portfolio demo, and a local generative model is large. Quoting source sentences needs neither, and it makes the faithfulness check a real comparison against the cited text.
- **One evidence bar.** The top reranked passage has to clear the threshold before any sentence is shown as an answer. Later passages in the top four can still contribute a sentence when they cover a question word the first passage missed. Passages shown after a refusal are labeled as context.
- **The threshold is not fit on the test questions.** It is chosen on the eight dev questions, with a tie broken toward refusing more.

## Limitations

- Thirty circulars cannot answer most regulatory questions. A refusal is the intended result, not a temporary gap to be filled from memory.
- PDF text extraction joins some line-break hyphens and leaves a few broken tokens. Hindi letterhead is discarded rather than translated.
- The quote writer does not paraphrase. An answer can include a neighboring sentence from the same passage, and a cross-encoder can rank a definitional paragraph above the sentence that actually states the rule. The SRVA example in the screenshot shows both: the funding sentence is cited, and so is the paragraph about who may open the account.
- Faithfulness here is a lexical check. It will punish a model that paraphrases cleanly, and it will not notice a quote that is faithful to the wrong circular. Re-run `scripts/run_eval.py` after changing `CITERAIL_LLM`; do not reuse the table above for that run.
- The dev split did not distinguish thresholds. A larger dev set could support a lower bar and fewer false refusals. That experiment was not run on the test questions.
- The index is static. Nothing in the app notices a circular that RBI or SEBI issues after this snapshot.

## Tests

```bash
pytest
```

The tests cover chunking, rank fusion, the quote writer, the metric arithmetic, the catalog size and source URLs, and the requirement that every labeled passage is a substring of the named chunk. They do not download the embedding model.

## Hugging Face Space

The live demo is [https://huggingface.co/spaces/Mudit08/citerail](https://huggingface.co/spaces/Mudit08/citerail).

The header of this README is a Gradio Space config for SDK 6.32.0. The Dockerfile is for a local container and is not the Space runtime while `sdk: gradio` is set.

1. Create a Space, choose Gradio, and push this repository.
2. CPU basic is enough. The corpus and the FAISS index are in the repo, so the Space does not re-embed the PDFs. The first start downloads the MiniLM embedder and the cross-encoder. A Hugging Face token is optional and only raises the download rate limit.
3. Leave `CITERAIL_LLM` unset, or set it to `extractive`, to run with no secrets.
4. To use a hosted model, add a Space secret `GROQ_API_KEY` or `HF_TOKEN` and set `CITERAIL_LLM` to `groq` or `huggingface`.
5. The app reads `PORT`, which Spaces set to 7860.

A container build is:

```bash
docker build -t citerail .
docker run --rm -p 7860:7860 citerail
```

The image is large because it installs PyTorch for sentence-transformers.

## License

[MIT](LICENSE). Copyright 2026 Mudit Sajal.
