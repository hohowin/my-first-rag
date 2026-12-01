from pathlib import Path

import pymupdf
import pytest

from rag.adapters.pdf_pymupdf import PyMuPdfLoader, check_ocr_languages
from rag.core.models import OcrUnavailableError, Page, PdfTooLargeError, UnreadablePdfError
from tests.helpers import FIXTURES, make_pdf, ocr_tessdata

pytestmark = pytest.mark.integration


def load(data: bytes, max_pages: int = 500) -> list[Page]:
    return PyMuPdfLoader().load(data, max_pages=max_pages)


def test_pdf_loads_one_page_per_pdf_page_one_based() -> None:
    pages = load(make_pdf(["First page text", "", "Third page text"]))
    assert [p.number for p in pages] == [1, 2, 3]
    assert "First page text" in pages[0].text
    assert pages[1].text.strip() == ""
    assert "Third page text" in pages[2].text


def test_pdf_corrupt_bytes_raise_unreadable() -> None:
    with pytest.raises(UnreadablePdfError):
        load(b"not a pdf at all")


def test_pdf_encrypted_raises_unreadable() -> None:
    data = make_pdf(["secret"], encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="u", owner_pw="o")
    with pytest.raises(UnreadablePdfError):
        load(data)


def test_pdf_more_pages_than_limit_raises_too_large() -> None:
    with pytest.raises(PdfTooLargeError, match="14 pages; the limit is 5"):
        load(make_pdf([f"page {i}" for i in range(14)]), max_pages=5)


@pytest.mark.parametrize(("name", "error"), [("encrypted.pdf", UnreadablePdfError)])
def test_pdf_fixture_errors(name: str, error: type[Exception]) -> None:
    with pytest.raises(error):
        load((FIXTURES / name).read_bytes())


def test_pdf_scanned_fixture_has_no_text_layer() -> None:
    pages = load((FIXTURES / "scanned.pdf").read_bytes())
    assert len(pages) == 3
    assert all(not p.text.strip() for p in pages)


# ---------- OCR (Task 31) ----------


@pytest.fixture
def tessdata() -> Path:
    return ocr_tessdata()


def test_ocr_reads_the_scanned_fixture(tessdata: Path) -> None:
    loader = PyMuPdfLoader(ocr_langs=["eng"], tessdata=tessdata)
    pages = loader.load((FIXTURES / "scanned.pdf").read_bytes(), max_pages=500)
    assert [p.number for p in pages] == [1, 2, 3]
    assert "contrastive pretraining" in pages[0].text
    assert "Top-1 accuracy" in pages[1].text
    assert all(p.ocr for p in pages)


def test_ocr_keeps_a_short_text_layer_when_ocr_reads_less(tessdata: Path) -> None:
    # "Part II" sits in an invisible text layer: OCR sees a blank page and reads nothing.
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Part II", render_mode=3)
    pages = PyMuPdfLoader(ocr_langs=["eng"], tessdata=tessdata).load(doc.tobytes(), 500)
    assert pages[0].text.strip() == "Part II"
    assert not pages[0].ocr


def test_a_broken_language_file_is_an_ocr_error_not_a_bad_pdf(tmp_path: Path) -> None:
    (tmp_path / "eng.traineddata").write_bytes(b"not a language file")
    loader = PyMuPdfLoader(ocr_langs=["eng"], tessdata=tmp_path)
    with pytest.raises(OcrUnavailableError, match=r"eng\.traineddata"):
        loader.load((FIXTURES / "scanned.pdf").read_bytes(), max_pages=500)


def test_ocr_leaves_pages_with_a_text_layer_alone(tmp_path: Path) -> None:
    # An empty tessdata folder would make any OCR call fail: text pages never reach it.
    loader = PyMuPdfLoader(ocr_langs=["eng"], tessdata=tmp_path)
    pages = loader.load((FIXTURES / "text.pdf").read_bytes(), max_pages=500)
    assert "contrastive pretraining" in pages[0].text
    assert not any(p.ocr for p in pages)


def test_check_ocr_languages_names_the_missing_file_and_where_to_get_it(tmp_path: Path) -> None:
    (tmp_path / "eng.traineddata").write_bytes(b"x")
    check_ocr_languages(tmp_path, ["eng"])
    with pytest.raises(OcrUnavailableError, match=r"chi_sim\.traineddata") as err:
        check_ocr_languages(tmp_path, ["eng", "chi_sim"])
    assert "github.com/tesseract-ocr/tessdata_fast" in str(err.value)
