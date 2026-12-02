"""CiteRail workbench. Deployable as a Hugging Face Gradio Space."""

from __future__ import annotations

import html
import json
import os

import spaces  # must be imported before torch, which sentence-transformers pulls in
import gradio as gr

from citerail.config import EMBED_MODEL, MANIFEST_PATH, QUESTIONS_PATH, RERANK_MODEL, refusal_threshold
from citerail.pipeline import ask

PORT = int(os.environ.get("PORT", "8741"))


def _manifest() -> list[dict]:
    if not MANIFEST_PATH.exists():
        return []
    return json.loads(MANIFEST_PATH.read_text())


def _examples() -> list[list[str]]:
    if not QUESTIONS_PATH.exists():
        return []
    rows = []
    for line in QUESTIONS_PATH.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("example"):
            rows.append([row["question"]])
    return rows


def _corpus_line(docs: list[dict]) -> str:
    if not docs:
        return "Index not built yet. Run python scripts/build_index.py."
    rbi = sum(1 for doc in docs if doc["regulator"] == "RBI")
    sebi = sum(1 for doc in docs if doc["regulator"] == "SEBI")
    return f"{len(docs)} public circulars · {rbi} RBI · {sebi} SEBI"


def _card(citation: dict, muted: bool) -> str:
    number = citation.get("n")
    label = f"[{number}]" if number else "Passage"
    date = citation.get("date_text") or "Date on the circular"
    number_line = citation.get("circular_number") or "Number on the circular"
    pdf = citation["pdf_url"]
    page = citation["page"]
    source = citation["source_url"]
    klass = "card muted" if muted else "card"
    return f"""
    <article class="{klass}" id="c{number or ''}">
      <header>
        <span class="chip">{html.escape(label)}</span>
        <span class="reg">{html.escape(citation['regulator'])}</span>
        <span class="score">rerank {citation['score']:.2f}</span>
      </header>
      <h3>{html.escape(citation['title'])}</h3>
      <p class="meta">{html.escape(number_line)} · {html.escape(date)} · page {page}, paragraph {citation['paragraph']}</p>
      <p class="passage">{html.escape(citation['text'])}</p>
      <p class="links">
        <a href="{html.escape(pdf)}#page={page}" target="_blank" rel="noreferrer">Official PDF</a>
        <a href="{html.escape(source)}" target="_blank" rel="noreferrer">Circular page</a>
      </p>
    </article>
    """


def _render(result) -> str:
    if result is None:
        return ""
    if result.refused:
        body = (
            '<section class="refusal">'
            '<p class="kicker">Not enough evidence</p>'
            f"<p>{html.escape(result.answer)}</p>"
            "</section>"
        )
        cards = "".join(_card(dict(item, n=None), muted=True) for item in result.closest)
        heading = "<h2>Closest passages</h2><p class='hint'>These did not clear the evidence bar.</p>"
    else:
        text = html.escape(result.answer)
        for citation in result.citations:
            token = f"[{citation.n}]"
            text = text.replace(
                token,
                f'<a class="cite" href="#c{citation.n}">{token}</a>',
            )
        text = text.replace("\n\n", "</p><p>")
        body = f'<section class="answer"><p>{text}</p></section>'
        cards = "".join(_card(citation.as_dict(), muted=False) for citation in result.citations)
        heading = "<h2>Cited passages</h2>"
    note = f"<p class='note'>{html.escape(result.note)}</p>" if result.note else ""
    backend = f"<p class='backend'>Answered with the {html.escape(result.backend)} writer.</p>"
    return f'<div class="rail">{body}{note}{backend}{heading}{cards}</div>'


@spaces.GPU(duration=120)
def respond(question: str, regulator: str):
    if not (question or "").strip():
        return "<p class='hint'>Ask a question about one of the indexed circulars.</p>"
    try:
        result = ask(question, regulator=regulator)
    except Exception as exc:
        return f"<p class='refusal'>The index could not answer that. {html.escape(str(exc))}</p>"
    return _render(result)


def build_demo() -> gr.Blocks:
    docs = _manifest()
    threshold = refusal_threshold()
    with gr.Blocks(title="CiteRail") as demo:
        gr.HTML(
            f"""
            <header class="top">
              <div>
                <p class="brand">CiteRail</p>
                <h1>Cited answers from public RBI and SEBI circulars</h1>
                <p class="lede">Every sentence is tied to a circular, a page, and a passage. If the indexed text does not support an answer, CiteRail says so.</p>
              </div>
              <div class="by">
                <p>Mudit Sajal</p>
                <p><a href="https://github.com/MUDITaidsml">MUDITaidsml</a></p>
              </div>
            </header>
            <p class="stats">{html.escape(_corpus_line(docs))} · evidence bar {threshold:.2f}</p>
            """
        )
        with gr.Row():
            with gr.Column(scale=4):
                question = gr.Textbox(
                    label="Question",
                    placeholder="For example: How may a Special Rupee Vostro Account be funded?",
                    lines=3,
                )
                with gr.Row():
                    regulator = gr.Radio(
                        ["All", "RBI", "SEBI"],
                        value="All",
                        label="Regulator",
                    )
                submit = gr.Button("Search the circulars", variant="primary")
                gr.Examples(
                    examples=_examples(),
                    inputs=[question],
                    label="Sample questions",
                )
            with gr.Column(scale=6):
                output = gr.HTML(value="<p class='hint'>The answer and its passages will land here.</p>")
        submit.click(respond, [question, regulator], output)
        question.submit(respond, [question, regulator], output)
        gr.HTML(
            f"""
            <footer class="foot">
              <p>Not legal advice. CiteRail searches a fixed set of public circulars and does not watch the web for amendments.</p>
              <p>Embeddings: {html.escape(EMBED_MODEL)}. Reranker: {html.escape(RERANK_MODEL)}. The language model is optional; the default writer quotes the retrieved sentences and needs no API key.</p>
            </footer>
            """
        )
    return demo


demo = build_demo()

CSS = """
:root { color-scheme: light; }
body, .gradio-container {
  background: #f4f1ea !important;
  color: #1c2430 !important;
  font-family: "Source Sans 3", "Segoe UI", sans-serif !important;
}
.gradio-container { max-width: 1120px !important; margin: 0 auto !important; padding: 28px 20px 48px !important; }
.top { display: flex; justify-content: space-between; gap: 24px; align-items: flex-end; border-bottom: 1px solid #d9d2c5; padding-bottom: 18px; }
.brand { letter-spacing: 0.16em; text-transform: uppercase; font-size: 12px; color: #0f6e6e; margin: 0 0 6px; font-weight: 600; }
.top h1 { font-family: "Source Serif 4", Georgia, serif; font-weight: 560; font-size: 34px; line-height: 1.15; margin: 0; color: #1c2430; }
.lede { max-width: 62ch; color: #3d4654; margin: 8px 0 0; }
.by { text-align: right; min-width: 140px; }
.by p { margin: 0; }
.by a { color: #0f6e6e; }
.stats { color: #5c6570; font-size: 14px; margin: 12px 0 18px; }
footer.foot, .foot { color: #5c6570; font-size: 13px; border-top: 1px solid #d9d2c5; margin-top: 28px; padding-top: 14px; }
.rail h2 { font-family: "Source Serif 4", Georgia, serif; font-size: 22px; margin: 22px 0 8px; }
.answer p { font-family: "Source Serif 4", Georgia, serif; font-size: 18px; line-height: 1.45; margin: 0 0 12px; }
.cite { color: #0f6e6e; font-weight: 600; text-decoration: none; font-family: "Source Sans 3", sans-serif; font-size: 14px; }
.refusal { background: #f8efe8; border-left: 3px solid #8c3a3a; padding: 12px 14px; }
.kicker { text-transform: uppercase; letter-spacing: 0.08em; font-size: 12px; color: #8c3a3a; margin: 0 0 6px; font-weight: 600; }
.hint, .note, .backend { color: #5c6570; font-size: 14px; }
.card { background: #fffcf7; border: 1px solid #e4dccf; border-radius: 10px; padding: 14px 16px; margin: 10px 0; }
.card.muted { opacity: 0.92; }
.card header { display: flex; gap: 10px; align-items: center; }
.chip { background: #0f6e6e; color: white; border-radius: 999px; padding: 2px 8px; font-size: 12px; }
.card.muted .chip { background: #8a8175; }
.reg { font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase; color: #0f6e6e; }
.score { margin-left: auto; color: #5c6570; font-variant-numeric: tabular-nums; font-size: 13px; }
.card h3 { font-size: 16px; margin: 8px 0 4px; }
.meta { color: #5c6570; font-size: 13px; margin: 0 0 8px; }
.passage { font-size: 14.5px; line-height: 1.45; margin: 0 0 8px; }
.links a { color: #0f6e6e; margin-right: 14px; font-size: 14px; }
button.primary, .primary { background: #0f6e6e !important; }
@media (max-width: 800px) {
  .top { flex-direction: column; align-items: flex-start; }
  .by { text-align: left; }
  .top h1 { font-size: 28px; }
}
"""

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=PORT,
        theme=gr.themes.Base(primary_hue="teal", neutral_hue="stone"),
        css=CSS,
        head=(
            '<link rel="preconnect" href="https://fonts.googleapis.com">'
            '<link href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600'
            '&family=Source+Serif+4:opsz,wght@8..60,520;8..60,600&display=swap" rel="stylesheet">'
        ),
        footer_links=[],
        show_error=True,
    )
