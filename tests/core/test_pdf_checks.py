import pytest

from rag.core.models import Page, PdfTooLargeError
from rag.core.pdf_checks import has_pdf_header, looks_scanned, needs_ocr, textless_pages


def pages(*lengths: int) -> list[Page]:
    return [Page(number=i, text="x" * n) for i, n in enumerate(lengths, 1)]


@pytest.mark.parametrize(
    ("lengths", "textless"),
    [
        ((0, 0, 0), [1, 2, 3]),
        ((0, 500, 0), [1, 3]),
        ((1, 7, 500), []),  # short real text ("Part II") is text, not a scan
        ((), []),
    ],
)
def test_textless_pages(lengths: tuple[int, ...], textless: list[int]) -> None:
    assert textless_pages(pages(*lengths)) == textless


def test_whitespace_does_not_count_as_text() -> None:
    assert textless_pages([Page(number=7, text=" \n\t" * 50)]) == [7]


@pytest.mark.parametrize(
    ("lengths", "scanned"),
    [
        ((0, 0, 0), True),
        ((6, 6, 19), True),  # e.g. only stamped page numbers: no usable text layer
        ((0, 0, 20), False),  # one page with real text is enough to ingest
        ((), False),
    ],
)
def test_looks_scanned_when_no_page_has_usable_text(
    lengths: tuple[int, ...], scanned: bool
) -> None:
    assert looks_scanned(pages(*lengths)) is scanned


def test_too_large_messages_name_the_limit_and_setting() -> None:
    assert str(PdfTooLargeError.for_pages(14, 5)) == (
        "The PDF has 14 pages; the limit is 5 pages (RAG_MAX_PAGES)."
    )
    assert str(PdfTooLargeError.for_size(63_200_000, 50)) == (
        "The file is 60.27 MB; the limit is 50 MB (RAG_MAX_FILE_MB)."
    )


@pytest.mark.parametrize(
    ("data", "is_pdf"),
    [
        (b"%PDF-1.7\n...", True),
        (b"\xef\xbb\xbf%PDF-1.4", True),  # BOM before the header
        (b" " * 1000 + b"%PDF-1.4", True),  # header within the first 1024 bytes
        (b" " * 1024 + b"%PDF-1.4", False),
        (b"hello world", False),
        (b"", False),
    ],
)
def test_has_pdf_header(data: bytes, is_pdf: bool) -> None:
    assert has_pdf_header(data) is is_pdf


@pytest.mark.parametrize(
    ("text", "ocr"),
    [("", True), (" \n ", True), ("- 3 -", True), ("x" * 19, True), ("x" * 20, False)],
)
def test_pages_below_usable_text_need_ocr(text: str, ocr: bool) -> None:
    # Same bar as looks_scanned: a stamped page number does not make a page readable.
    assert needs_ocr(text) is ocr
