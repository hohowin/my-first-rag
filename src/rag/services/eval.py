"""Golden-set evaluation (US-015): run every question through the real ask path and score it.

File reading and result writing stay in the entrypoint; this service takes bytes and returns
a report.
"""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any

import yaml

from rag.core.eval import (
    ItemResult,
    citation_validity,
    hit_at_k,
    percentile,
    refusal_correctness,
)
from rag.core.models import Answer, RagError
from rag.services.ask import AskService
from rag.services.ingest import IngestService

# D-13 targets. Latency is recorded, not gated.
TARGETS: dict[str, float] = {
    "hit_at_k": 0.80,
    "citation_validity": 0.90,
    "refusal_correctness": 0.80,  # >= 4 of 5 out-of-scope questions
}


class GoldenSetError(RagError):
    """The golden file is not valid YAML or has a malformed item."""


@dataclass(frozen=True, slots=True)
class GoldenItem:
    question: str
    doc: str | None  # filename; None for out-of-scope questions (asked across all docs)
    expected_pages: tuple[int, ...]
    out_of_scope: bool


@dataclass(frozen=True, slots=True)
class GoldenSet:
    docs: list[str]  # paths, read by the caller
    items: list[GoldenItem]


@dataclass(frozen=True)
class EvalReport:
    results: list[ItemResult]
    metrics: dict[str, float]


def parse_golden(text: str) -> GoldenSet:
    try:
        raw: Any = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise GoldenSetError(f"golden file is not valid YAML: {exc}") from exc
    docs = [str(d) for d in raw.get("docs", [])]
    names = [PurePath(d).name for d in docs]
    shared = sorted({n for n in names if names.count(n) > 1})
    if shared:  # items name docs by filename
        raise GoldenSetError(f"golden docs share a filename: {', '.join(shared)}")
    items = [_parse_item(i, n) for n, i in enumerate(raw.get("items", []), 1)]
    return GoldenSet(docs=docs, items=items)


def _parse_item(raw: Any, n: int) -> GoldenItem:
    if not isinstance(raw, dict) or not raw.get("question"):
        raise GoldenSetError(f"golden item {n}: needs a question")
    out_of_scope = bool(raw.get("out_of_scope", False))
    try:
        pages = tuple(int(p) for p in raw.get("expected_pages", []))
    except (TypeError, ValueError) as exc:
        raise GoldenSetError(f"golden item {n}: expected_pages must be integers") from exc
    if out_of_scope == bool(pages):
        raise GoldenSetError(
            f"golden item {n}: give expected_pages or out_of_scope: true, not both"
        )
    doc = None if out_of_scope else str(raw.get("doc") or "")
    if not out_of_scope and not doc:
        raise GoldenSetError(f"golden item {n}: in-scope items need a doc")
    return GoldenItem(str(raw["question"]), doc, pages, out_of_scope)


class EvalService:
    def __init__(
        self,
        ingest: IngestService,
        ask: AskService,
        top_k: int,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._ingest = ingest
        self._ask = ask
        self._top_k = top_k
        self._clock = clock

    def run(
        self,
        golden: GoldenSet,
        files: Mapping[str, bytes],
        on_item: Callable[[int, int], None] | None = None,
    ) -> EvalReport:
        """Ingest the golden docs (duplicates are skipped), then score every item."""
        doc_ids = {
            PurePath(path).name: self._ingest.ingest(files[path], PurePath(path).name).doc_id
            for path in golden.docs
        }
        results = []
        for n, item in enumerate(golden.items, 1):
            results.append(self._score(item, doc_ids))
            if on_item:
                on_item(n, len(golden.items))
        return EvalReport(results=results, metrics=self._metrics(results))

    def _score(self, item: GoldenItem, doc_ids: Mapping[str, str]) -> ItemResult:
        start = self._clock()
        try:
            doc_id = None
            if item.doc is not None:
                if item.doc not in doc_ids:
                    raise KeyError(f"{item.doc} is not in the golden docs list")
                doc_id = doc_ids[item.doc]
            stream = self._ask.ask(item.question, doc_id)
            for _ in stream:
                pass
        except Exception as exc:  # one bad item must not stop the run (counts as a miss)
            return self._result(item, start, error=f"{type(exc).__name__}: {exc}")
        retrieved = tuple(r.chunk.page for r in stream.retrieved)
        return self._result(item, start, retrieved, stream.answer)

    def _result(
        self,
        item: GoldenItem,
        start: float,
        retrieved: tuple[int, ...] = (),
        answer: Answer | None = None,
        error: str | None = None,
    ) -> ItemResult:
        return ItemResult(
            question=item.question,
            doc=item.doc,
            out_of_scope=item.out_of_scope,
            expected_pages=item.expected_pages,
            retrieved_pages=retrieved,
            status=answer.status if answer else None,
            cited_pages=tuple(c.page for c in answer.citations) if answer else (),
            latency_ms=(self._clock() - start) * 1000,
            error=error,
            reason=answer.reason.value if answer and answer.reason else None,
        )

    def _metrics(self, results: list[ItemResult]) -> dict[str, float]:
        latencies = [r.latency_ms for r in results if r.error is None]
        return {
            "hit_at_k": hit_at_k(results, self._top_k),
            "citation_validity": citation_validity(results),
            "refusal_correctness": refusal_correctness(results),
            "latency_p50_ms": percentile(latencies, 50),
            "latency_p95_ms": percentile(latencies, 95),
        }
