"""Streamlit UI (US-012, US-013): upload PDFs, ask, see a cited and validated answer.

Run: uv run streamlit run src/rag/entrypoints/streamlit_app.py
All rules live in services and core; wording lives in entrypoints/messages.py; this file
only renders them.

Everything derived from PDFs, including the model's answer, is shown as plain text: a PDF
can carry a prompt injection, and Markdown images or links in an answer would make the
browser fetch attacker URLs (D-15).
"""

from collections.abc import Callable
from typing import Literal

import streamlit as st
from pydantic import ValidationError

from rag.bootstrap import Container, build
from rag.config import Settings
from rag.core.models import AnswerStatus, Document, NotFoundReason, RagError, short_id
from rag.entrypoints.messages import Kind, doc_line, error_message, ingest_message, pages

# Status is shown with text, icon and colour, so it never relies on colour alone.
BadgeColor = Literal["green", "gray", "red"]
BADGES: dict[AnswerStatus, tuple[str, BadgeColor]] = {
    AnswerStatus.ANSWERED: (":material/verified:", "green"),
    AnswerStatus.NOT_FOUND: (":material/search_off:", "gray"),
    AnswerStatus.UNVERIFIED: (":material/warning:", "red"),
}
ALERTS: dict[Kind, Callable[[str], object]] = {
    "success": st.success,
    "info": st.info,
    "error": st.error,
}

st.set_page_config(page_title="Chat with your PDFs", page_icon=":material/description:")


@st.cache_resource
def get_app() -> tuple[Settings, Container]:
    settings = Settings()
    return settings, build(settings)


@st.cache_data(ttl=5, show_spinner=False)
def ollama_problem() -> str | None:
    """Banner check, cached briefly so widget changes do not call Ollama on every rerun.
    Ingest and ask still check live right before they run."""
    try:
        get_app()[1].health("ask")
    except RagError as exc:
        return str(exc)
    return None


def ingest_upload(c: Container, name: str, data: bytes) -> tuple[Kind, str]:
    """Index one uploaded file; returns the sidebar log entry."""
    bar = st.empty()
    try:
        c.health("ingest")
        progress = bar.progress(0.0, text=f"Embedding {name}")

        def show_progress(done: int, total: int) -> None:
            progress.progress(done / total, text=f"Embedding {name}")

        return ingest_message(name, c.ingest.ingest(data, name, on_progress=show_progress))
    except RagError as exc:
        return error_message(name, exc)
    finally:
        bar.empty()


def render_answer(c: Container, question: str, doc_id: str | None) -> None:
    slot = st.empty()
    try:
        c.health("ask")
        stream = c.ask.ask(question, doc_id=doc_id)
        streamed = ""
        for token in stream:
            streamed += token
            slot.text(streamed)  # plain text: no Markdown images or links (see module doc)
    except RagError as exc:
        slot.empty()  # never leave a partial, ungraded answer on screen
        st.error(str(exc))
        return

    answer = stream.answer
    if answer.reason is NotFoundReason.MODEL_DECLINED:
        slot.text(answer.text)  # replace the bare NOT_FOUND token with the readable message
    icon, color = BADGES[answer.status]
    st.badge(answer.status.value, icon=icon, color=color)
    if answer.citations:
        st.caption("Cited pages: " + pages(answer.citations))
    if answer.invalid_citations:
        st.warning(
            f"These cited pages were not among the retrieved chunks: "
            f"{pages(answer.invalid_citations)}. Check the sources before trusting this answer.",
            title="Unverified citations",
        )
    if stream.sources:
        with st.expander("Retrieved chunks"):
            for s in stream.sources:
                st.text(f"p. {s.chunk.page} · {s.chunk.filename} · score {s.score:.3f}")
                st.text(s.chunk.text)
                st.divider()


try:
    settings, container = get_app()
except (ValidationError, RagError) as exc:
    st.error(str(exc), title="Cannot start")
    st.stop()

# file_id -> log entry, in upload order. The uploader keeps its files across reruns, so a
# file is ingested only the first time its id is seen.
log: dict[str, tuple[Kind, str]] = st.session_state.setdefault("ingest_log", {})

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader(
        "Upload PDFs",
        type="pdf",
        accept_multiple_files=True,
        max_upload_size=settings.max_file_mb,
    )
    for upload in uploads or []:
        if upload.file_id not in log:
            log[upload.file_id] = ingest_upload(container, upload.name, upload.getvalue())

    for kind, message in list(log.values())[-5:]:
        ALERTS[kind](message)

    try:
        docs: list[Document] = container.library.list()
    except RagError as exc:
        docs = []
        st.error(f"Cannot list documents: {exc}")
    if docs:
        st.subheader("Indexed")
        for d in docs:
            st.text(doc_line(d))
    else:
        st.caption("No documents indexed yet.")

st.title("Chat with your PDFs")
if problem := ollama_problem():
    st.warning(problem, title="Ollama is not ready", icon=":material/cloud_off:")
labels: dict[str | None, str] = {None: "All documents"} | {
    d.doc_id: f"{d.filename} ({short_id(d.doc_id)})" for d in docs
}
with st.form("ask"):
    selected = st.selectbox("Document", list(labels), format_func=labels.__getitem__)
    question = st.text_input("Question", placeholder="What does the paper evaluate on?")
    asked = st.form_submit_button("Ask", icon=":material/send:", type="primary")

if asked and question.strip():
    render_answer(container, question.strip(), selected)
