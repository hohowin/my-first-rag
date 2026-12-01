"""E2E-1: upload a PDF, ask, and see a streamed answer with a valid citation."""

import pytest
from playwright.sync_api import Page, expect

from tests.e2e.pages import SLOW, ask, expect_listed, upload
from tests.helpers import FIXTURES

pytestmark = pytest.mark.e2e

# The fake embedder scores word overlap: this question shares most words with page 2
# of tests/fixtures/text.pdf, so retrieval puts page 2 first and the fake LLM cites it.
QUESTION = "Do we evaluate on ImageNet, CIFAR-100 and COCO?"


def test_upload_ask_cited_answer(page: Page, app_url: str) -> None:
    page.goto(app_url)
    upload(page, FIXTURES / "text.pdf")
    expect_listed(page, FIXTURES / "text.pdf", pages=3, chunks=3)
    ask(page, QUESTION)

    main = page.get_by_test_id("stMain")
    expect(main).to_contain_text("[p. 2]", timeout=SLOW)  # streamed answer with citation
    expect(main).to_contain_text("ANSWERED")
    expect(main).to_contain_text("Cited pages: 2")

    page.get_by_text("Retrieved chunks").click()
    expect(main).to_contain_text("p. 2 · text.pdf")


def test_chunk_text_is_shown_as_plain_text(page: Page, app_url: str) -> None:
    """Chunk text comes from untrusted PDFs: it must be rendered by st.text, never as
    Markdown or HTML."""
    page.goto(app_url)
    upload(page, FIXTURES / "text.pdf")
    expect_listed(page, FIXTURES / "text.pdf", pages=3, chunks=3)
    ask(page, QUESTION)
    page.get_by_text("Retrieved chunks").click(timeout=SLOW)

    expander = page.get_by_test_id("stExpander")
    chunk = expander.get_by_test_id("stText").filter(has_text="ImageNet")
    expect(chunk.first).to_be_visible()
    expect(
        expander.get_by_test_id("stMarkdownContainer").filter(has_text="ImageNet")
    ).to_have_count(0)
