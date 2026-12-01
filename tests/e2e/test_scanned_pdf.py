"""E2E-3: a scanned PDF is rejected with the exact message and the app stays usable; with
OCR on, the same PDF is indexed (Task 31)."""

from pathlib import Path

import pytest
from playwright.sync_api import Page, expect

from tests.e2e.conftest import streamlit_server
from tests.e2e.pages import SLOW, expect_listed, upload
from tests.helpers import FIXTURES, ocr_tessdata

pytestmark = pytest.mark.e2e


def test_scanned_pdf_error_then_valid_upload_succeeds(page: Page, app_url: str) -> None:
    page.goto(app_url)
    sidebar = page.get_by_test_id("stSidebar")

    upload(page, FIXTURES / "scanned.pdf")
    expect(sidebar).to_contain_text(
        "scanned.pdf: This PDF appears to be scanned. Set RAG_OCR=on to read it with OCR.",
        timeout=SLOW,
    )
    expect(sidebar).not_to_contain_text("scanned.pdf · ")  # not indexed

    upload(page, FIXTURES / "text.pdf")
    expect_listed(page, FIXTURES / "text.pdf", pages=3, chunks=3)


def test_ollama_unavailable_banner_on_load(page: Page, tmp_path: Path) -> None:
    with streamlit_server(
        tmp_path / "chroma", RAG_ADAPTERS="real", RAG_OLLAMA_HOST="http://127.0.0.1:9"
    ) as url:
        page.goto(url)
        expect(page.get_by_test_id("stMain")).to_contain_text("Ollama is not running", timeout=SLOW)
        expect(page.get_by_label("Question")).to_be_visible()  # the app still renders


def test_scanned_pdf_is_indexed_with_ocr_on(page: Page, tmp_path: Path) -> None:
    tessdata = ocr_tessdata()
    with streamlit_server(tmp_path / "chroma", RAG_OCR="on", RAG_TESSDATA=str(tessdata)) as url:
        page.goto(url)
        upload(page, FIXTURES / "scanned.pdf")
        # The chunk count depends on OCR output, so only the page count is exact.
        expect(page.get_by_test_id("stSidebar")).to_contain_text(
            "scanned.pdf · 3 pages · ", timeout=SLOW
        )
