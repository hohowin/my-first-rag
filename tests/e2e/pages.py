"""Shared Playwright steps for the Streamlit app."""

from pathlib import Path

from playwright.sync_api import Page, expect

SLOW = 30_000  # first run imports Chroma and builds the store


def upload(page: Page, pdf: Path) -> None:
    """Upload, then wait for this file's log entry and for the rerun to finish. On a
    re-upload the document list is already shown while the upload's rerun still runs, and
    a click made then can be lost, so the status-widget wait is what makes this safe."""
    sidebar = page.get_by_test_id("stSidebar")
    sidebar.get_by_test_id("stFileUploaderDropzoneInput").set_input_files(pdf)
    expect(sidebar.get_by_test_id("stAlert").filter(has_text=pdf.name).last).to_be_visible(
        timeout=SLOW
    )
    expect(page.get_by_test_id("stStatusWidget")).to_be_hidden(timeout=SLOW)


def ask(page: Page, question: str) -> None:
    page.get_by_label("Question").fill(question)
    page.get_by_role("button", name="Ask").click()


def expect_listed(page: Page, pdf: Path, pages: int, chunks: int) -> None:
    expect(page.get_by_test_id("stSidebar")).to_contain_text(
        f"{pdf.name} · {pages} pages · {chunks} chunks", timeout=SLOW
    )
