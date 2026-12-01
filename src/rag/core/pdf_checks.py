"""Rules for PDFs the system can't handle (US-008). Pure: no I/O."""

from collections.abc import Sequence

from rag.core.models import Page

MIN_PAGE_CHARS = 20  # a page needs this many non-whitespace characters to count as usable text
PDF_MAGIC = b"%PDF-"
MAGIC_WINDOW = 1024  # the PDF spec allows the header anywhere in the first 1024 bytes


def has_pdf_header(data: bytes) -> bool:
    """Cheap content sniff before hashing or parsing: is this a PDF at all?"""
    return PDF_MAGIC in data[:MAGIC_WINDOW]


def text_chars(text: str) -> int:
    """Non-whitespace characters: how much real text a page holds."""
    return len("".join(text.split()))


def textless_pages(pages: Sequence[Page]) -> list[int]:
    """Numbers of the pages with no text layer at all (scanned or image-only). Ingest skips
    and reports them. Short real text, e.g. a "Part II" divider, is kept."""
    return [p.number for p in pages if text_chars(p.text) == 0]


def needs_ocr(text: str) -> bool:
    """True if a page's text layer is not usable text, e.g. empty or a stamped page number."""
    return text_chars(text) < MIN_PAGE_CHARS


def looks_scanned(pages: Sequence[Page]) -> bool:
    """True if no page has usable text, e.g. a scan with only stamped page numbers."""
    return bool(pages) and all(needs_ocr(p.text) for p in pages)
