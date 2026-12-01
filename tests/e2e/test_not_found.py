"""E2E-2: an out-of-scope question is stopped by the retrieval gate."""

import pytest
from playwright.sync_api import Page, expect

from tests.e2e.pages import SLOW, ask, expect_listed, upload
from tests.helpers import FIXTURES

pytestmark = pytest.mark.e2e


def test_out_of_scope_question_shows_not_found_without_generated_text(
    page: Page, app_url: str
) -> None:
    page.goto(app_url)
    upload(page, FIXTURES / "text.pdf")
    expect_listed(page, FIXTURES / "text.pdf", pages=3, chunks=3)

    ask(page, "What is the capital of Peru?")

    main = page.get_by_test_id("stMain")
    expect(main).to_contain_text("No relevant content found in your documents", timeout=SLOW)
    expect(main).to_contain_text("NOT_FOUND")
    expect(main).not_to_contain_text("According to the document")  # no LLM output
    expect(main).not_to_contain_text("Cited pages")
    expect(main.get_by_text("Retrieved chunks")).to_have_count(0)
