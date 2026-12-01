"""Metrics checked against hand-computed fixtures (US-015)."""

import pytest

from rag.core.eval import (
    ItemResult,
    citation_validity,
    hit_at_k,
    percentile,
    refusal_correctness,
)
from rag.core.models import AnswerStatus

A, N, U = AnswerStatus.ANSWERED, AnswerStatus.NOT_FOUND, AnswerStatus.UNVERIFIED


def item(
    expected: tuple[int, ...] = (),
    retrieved: tuple[int, ...] = (),
    status: AnswerStatus | None = A,
    out_of_scope: bool = False,
    latency_ms: float = 100.0,
    error: str | None = None,
) -> ItemResult:
    return ItemResult(
        question="q",
        doc=None if out_of_scope else "a.pdf",
        out_of_scope=out_of_scope,
        expected_pages=expected,
        retrieved_pages=retrieved,
        status=status,
        cited_pages=(),
        latency_ms=latency_ms,
        error=error,
    )


# Hand-computed fixture: 4 in-scope items, 2 out-of-scope.
RESULTS = [
    item(expected=(3,), retrieved=(3, 5, 6, 9), status=A),  # hit, valid
    item(expected=(7,), retrieved=(1, 2, 4, 6, 7), status=U),  # p7 is 5th: miss at k=4
    item(expected=(2, 8), retrieved=(8,), status=N),  # hit (any expected page), refused
    item(expected=(4,), error="Ollama down", status=None),  # error: miss everywhere
    item(out_of_scope=True, status=N),  # correct refusal
    item(out_of_scope=True, status=A),  # wrongly answered
]


def test_hit_at_k_counts_any_expected_page_within_top_k() -> None:
    assert hit_at_k(RESULTS, k=4) == pytest.approx(2 / 4)
    assert hit_at_k(RESULTS, k=5) == pytest.approx(3 / 4)


def test_citation_validity_is_answered_share_of_attempted_answers() -> None:
    # Attempts = in-scope items that answered or failed: ANSWERED, UNVERIFIED, error.
    # NOT_FOUND is a refusal, not an attempt. Valid = ANSWERED only.
    assert citation_validity(RESULTS) == pytest.approx(1 / 3)


def test_refusal_correctness_on_out_of_scope_only() -> None:
    assert refusal_correctness(RESULTS) == pytest.approx(1 / 2)


def test_metrics_are_zero_when_there_is_nothing_to_measure() -> None:
    assert hit_at_k([], k=4) == 0.0
    assert citation_validity([item(expected=(1,), status=N)]) == 0.0
    assert refusal_correctness([item(expected=(1,))]) == 0.0


@pytest.mark.parametrize(
    ("values", "p", "expected"),
    [
        ([10.0], 50, 10.0),
        ([1.0, 2.0, 3.0, 4.0], 50, 2.5),  # linear interpolation between ranks
        ([1.0, 2.0, 3.0, 4.0, 5.0], 95, 4.8),
        ([5.0, 1.0, 3.0], 0, 1.0),  # input order does not matter
        ([5.0, 1.0, 3.0], 100, 5.0),
    ],
)
def test_percentile(values: list[float], p: float, expected: float) -> None:
    assert percentile(values, p) == pytest.approx(expected)


def test_percentile_of_nothing_is_zero() -> None:
    assert percentile([], 50) == 0.0
