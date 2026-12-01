import pytest
from pydantic import ValidationError

from rag.core import models as m
from tests.helpers import make_chunk


def test_chunk_is_immutable() -> None:
    c = make_chunk()
    with pytest.raises(ValidationError):
        c.text = "changed"  # type: ignore[misc]  # mutation is the point of the test


@pytest.mark.parametrize(
    "overrides",
    [{"page": 0}, {"chunk_index": -1}, {"text": "   "}, {"doc_id": "not-a-sha256"}],
)
def test_chunk_rejects_invalid_fields(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        make_chunk(**overrides)


def test_page_numbers_are_one_based() -> None:
    with pytest.raises(ValidationError):
        m.Page(number=0, text="x")


def test_answer_status_values() -> None:
    assert {s.value for s in m.AnswerStatus} == {"ANSWERED", "NOT_FOUND", "UNVERIFIED"}


def test_answer_cited_pages() -> None:
    answer = m.Answer(
        status=m.AnswerStatus.ANSWERED,
        text="x [p. 3] y [p. 7]",
        citations=(m.Citation(page=3, valid=True), m.Citation(page=7, valid=False)),
        sources=(m.RetrievedChunk(chunk=make_chunk(page=3), score=0.7),),
    )
    assert answer.invalid_citations == (m.Citation(page=7, valid=False),)


@pytest.mark.parametrize(
    "error",
    [
        m.ScannedPdfError,
        m.PdfTooLargeError,
        m.UnreadablePdfError,
        m.OllamaUnavailableError,
        m.ModelMissingError,
        m.DocumentNotFoundError,
    ],
)
def test_typed_errors_share_a_base(error: type[m.RagError]) -> None:
    assert issubclass(error, m.RagError)
