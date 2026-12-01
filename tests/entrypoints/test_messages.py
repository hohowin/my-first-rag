from rag.core.models import Document
from rag.entrypoints.messages import ingest_message
from tests.helpers import DOC_A


def doc(skipped: tuple[int, ...] = ()) -> Document:
    return Document(
        doc_id=DOC_A, filename="x.pdf", page_count=20, chunk_count=9, skipped_pages=skipped
    )


def test_ingest_message_without_skipped_pages() -> None:
    assert ingest_message("x.pdf", doc()) == (
        "success",
        "Indexed x.pdf: 20 pages, 9 chunks (doc_id=aaaaaaaaaaaa)",
    )


def test_ingest_message_names_the_skipped_pages() -> None:
    kind, text = ingest_message("x.pdf", doc((4, 7, 9)))
    assert kind == "success"
    assert text == (
        "Indexed x.pdf: 17 of 20 pages, 9 chunks (doc_id=aaaaaaaaaaaa). "
        "Skipped 3 pages with no text (scanned or image-only, not searchable): 4, 7, 9"
    )


def test_ingest_message_uses_singular_for_one_skipped_page() -> None:
    _, text = ingest_message("x.pdf", doc((4,)))
    assert "19 of 20 pages" in text
    assert text.endswith("Skipped 1 page with no text (scanned or image-only, not searchable): 4")


def test_ingest_message_shortens_a_long_skipped_list() -> None:
    _, text = ingest_message("x.pdf", doc(tuple(range(1, 16))))
    assert text.endswith(": 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 and 5 more")
