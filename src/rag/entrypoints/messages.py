"""User-facing wording shared by every entrypoint (CLI, Streamlit). Styling stays in each
adapter; only the words live here, so the UIs and their tests cannot drift apart."""

from collections.abc import Sequence
from typing import Literal

from rag.core.models import Citation, Document, short_id
from rag.services.ingest import Duplicate

Kind = Literal["success", "info", "error"]
MAX_LISTED_PAGES = 10


def ingest_message(name: str, result: Document | Duplicate) -> tuple[Kind, str]:
    if isinstance(result, Duplicate):
        return "info", f"{name} is already indexed (doc_id={short_id(result.doc_id)})"
    skipped = result.skipped_pages
    indexed = f"{result.page_count - len(skipped)} of " if skipped else ""
    text = (
        f"Indexed {name}: {indexed}{result.page_count} pages, {result.chunk_count} chunks "
        f"(doc_id={short_id(result.doc_id)})"
    )
    if skipped:
        text += f". {skipped_message(skipped)}"
    return "success", text


def skipped_message(skipped: Sequence[int]) -> str:
    listed = ", ".join(str(p) for p in skipped[:MAX_LISTED_PAGES])
    more = len(skipped) - MAX_LISTED_PAGES
    if more > 0:
        listed += f" and {more} more"
    noun = "page" if len(skipped) == 1 else "pages"
    return (
        f"Skipped {len(skipped)} {noun} with no text (scanned or image-only, not searchable): "
        f"{listed}"
    )


def error_message(name: str, exc: Exception) -> tuple[Kind, str]:
    return "error", f"{name}: {exc}"


def pages(citations: Sequence[Citation]) -> str:
    return ", ".join(str(c.page) for c in citations)


def doc_line(doc: Document) -> str:
    return f"{doc.filename} · {doc.page_count} pages · {doc.chunk_count} chunks"
