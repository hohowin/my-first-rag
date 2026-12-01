"""Golden-set metrics (US-015, D-13). Pure: no I/O.

- hit@k: retrieval quality. In-scope questions whose expected page is in the top-k chunks.
- citation validity (North Star): of the in-scope answers the system attempted, the share
  whose citations were all among the retrieved chunks (status ANSWERED).
- refusal correctness: out-of-scope questions answered NOT_FOUND.
Per-item errors count as misses everywhere.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from rag.core.models import AnswerStatus


@dataclass(frozen=True, slots=True)
class ItemResult:
    question: str
    doc: str | None
    out_of_scope: bool
    expected_pages: tuple[int, ...]
    retrieved_pages: tuple[int, ...]  # raw top-k order, before the score gate
    status: AnswerStatus | None  # None when the item errored
    cited_pages: tuple[int, ...]
    latency_ms: float
    error: str | None = None
    reason: str | None = None  # NotFoundReason value: who refused (gate or model)


def _ratio(hits: int, total: int) -> float:
    return hits / total if total else 0.0


def hit_at_k(results: Sequence[ItemResult], k: int) -> float:
    in_scope = [r for r in results if not r.out_of_scope]
    hits = sum(
        1
        for r in in_scope
        if r.error is None and set(r.expected_pages) & set(r.retrieved_pages[:k])
    )
    return _ratio(hits, len(in_scope))


def citation_validity(results: Sequence[ItemResult]) -> float:
    attempts = [r for r in results if not r.out_of_scope and r.status is not AnswerStatus.NOT_FOUND]
    valid = sum(1 for r in attempts if r.error is None and r.status is AnswerStatus.ANSWERED)
    return _ratio(valid, len(attempts))


def refusal_correctness(results: Sequence[ItemResult]) -> float:
    oos = [r for r in results if r.out_of_scope]
    refused = sum(1 for r in oos if r.error is None and r.status is AnswerStatus.NOT_FOUND)
    return _ratio(refused, len(oos))


def percentile(values: Sequence[float], p: float) -> float:
    """Linear interpolation between closest ranks (the numpy default)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p / 100
    lo, hi = math.floor(rank), math.ceil(rank)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)
