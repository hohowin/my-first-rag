"""PdfLoaderPort with PyMuPDF. Every parser failure becomes UnreadablePdfError.

With OCR on, pages without usable text are read by PyMuPDF's bundled Tesseract, which
needs only the language files (docs/spike-notes.md, Task 30).
"""

from collections.abc import Sequence
from pathlib import Path

import pymupdf

from rag.core.models import OcrUnavailableError, Page, PdfTooLargeError, UnreadablePdfError
from rag.core.pdf_checks import needs_ocr, text_chars

OCR_DPI = 150  # Task 30: 300 dpi is 25-40% slower for no gain; the 72 dpi default is too low


def check_ocr_languages(tessdata: Path, langs: Sequence[str]) -> None:
    """Raises OcrUnavailableError naming the first missing language file."""
    for lang in langs:
        if not (tessdata / f"{lang}.traineddata").is_file():
            raise OcrUnavailableError.for_language(lang, str(tessdata))


class PyMuPdfLoader:
    def __init__(self, ocr_langs: Sequence[str] = (), tessdata: Path | None = None) -> None:
        """OCR is on when `ocr_langs` is not empty."""
        self._ocr_langs = list(ocr_langs)
        self._tessdata = tessdata

    def load(self, data: bytes, max_pages: int) -> list[Page]:
        try:
            doc = pymupdf.open(stream=data, filetype="pdf")
        except Exception as exc:  # malformed input must never crash the caller
            raise UnreadablePdfError("The file is not a readable PDF.") from exc
        with doc:
            if doc.needs_pass:
                raise UnreadablePdfError("The PDF is password-protected.")
            if doc.page_count > max_pages:  # before extraction: bounds time and memory
                raise PdfTooLargeError.for_pages(doc.page_count, max_pages)
            try:
                return [self._page(i + 1, page) for i, page in enumerate(doc)]
            except OcrUnavailableError:
                raise
            except Exception as exc:
                raise UnreadablePdfError("The PDF could not be parsed.") from exc

    def _page(self, number: int, page: pymupdf.Page) -> Page:
        text: str = page.get_text("text")
        if not self._ocr_langs or not needs_ocr(text):
            return Page(number=number, text=text)
        try:
            textpage = page.get_textpage_ocr(
                language="+".join(self._ocr_langs),
                dpi=OCR_DPI,
                full=True,
                tessdata=str(self._tessdata) if self._tessdata else None,
            )
        except Exception as exc:  # a damaged language file, not a damaged PDF
            raise OcrUnavailableError.failed(self._ocr_langs, str(self._tessdata)) from exc
        ocr_text: str = page.get_text("text", textpage=textpage)
        # OCR replaces the text layer only if it reads more: short real text ("Part II") stays.
        if text_chars(ocr_text) > text_chars(text):
            return Page(number=number, text=ocr_text, ocr=True)
        return Page(number=number, text=text)
