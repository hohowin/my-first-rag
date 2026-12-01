from collections.abc import Iterator

import pytest

from rag.adapters.fakes import FakeLLM, HashEmbedder, InMemoryStore
from rag.core.chunking import ChunkingConfig
from rag.core.models import AnswerStatus, OllamaUnavailableError, Page
from rag.services.ask import AskService
from rag.services.eval import EvalService, GoldenItem, GoldenSet, GoldenSetError, parse_golden
from rag.services.ingest import IngestService

PAGES = {
    b"%PDF-a": [
        Page(number=1, text="The encoder has six identical layers stacked together."),
        Page(number=2, text="The model uses eight parallel attention heads."),
    ],
    b"%PDF-b": [Page(number=1, text="The retriever searches a Wikipedia index of passages.")],
}
FILES = {"samples/a.pdf": b"%PDF-a", "samples/b.pdf": b"%PDF-b"}


class BytesLoader:
    def load(self, data: bytes, max_pages: int) -> list[Page]:
        return PAGES[data]


class FlakyLLM(FakeLLM):
    """Fails on the questions given; answers the rest like FakeLLM."""

    def __init__(self, fail_on: str) -> None:
        self.fail_on = fail_on

    def stream(self, system: str, prompt: str) -> Iterator[str]:
        if self.fail_on in prompt:
            raise OllamaUnavailableError("connection dropped")
        return super().stream(system, prompt)


def service(llm: FakeLLM | None = None) -> EvalService:
    store, emb = InMemoryStore(), HashEmbedder()
    ingest = IngestService(
        loader=BytesLoader(),
        embedder=emb,
        store=store,
        chunking=ChunkingConfig(chunk_size=50, overlap=5, min_fragment=2),
    )
    ask = AskService(embedder=emb, store=store, llm=llm or FakeLLM(), top_k=4, score_threshold=0.1)
    ticks = iter(range(0, 10_000, 5))
    return EvalService(ingest=ingest, ask=ask, top_k=4, clock=lambda: next(ticks) / 1000)


GOLDEN = GoldenSet(
    docs=["samples/a.pdf", "samples/b.pdf"],
    items=[
        GoldenItem("How many attention heads are used?", "a.pdf", (2,), False),
        GoldenItem("How many identical layers does the encoder have?", "a.pdf", (1,), False),
        GoldenItem("What does the retriever search?", "b.pdf", (1,), False),
        GoldenItem("Capital city Peru?", None, (), True),  # shares no words with the fixture
    ],
)


def test_run_scores_every_item_and_computes_metrics() -> None:
    report = service().run(GOLDEN, FILES)
    assert [r.question for r in report.results] == [i.question for i in GOLDEN.items]
    heads = report.results[0]
    assert heads.retrieved_pages[0] == 2
    assert heads.status is AnswerStatus.ANSWERED
    assert heads.cited_pages == (2,)
    assert heads.latency_ms == pytest.approx(5.0)  # fake clock ticks 5 ms per call
    assert report.metrics["hit_at_k"] == pytest.approx(1.0)
    assert report.metrics["citation_validity"] == pytest.approx(1.0)
    assert report.metrics["refusal_correctness"] == pytest.approx(1.0)
    assert report.metrics["latency_p50_ms"] == pytest.approx(5.0)
    assert report.results[3].reason == "BELOW_THRESHOLD"  # the gate, not the model, refused


def test_in_scope_retrieval_is_restricted_to_the_items_document() -> None:
    report = service().run(GOLDEN, FILES)
    retriever = report.results[2]
    assert retriever.doc == "b.pdf"
    assert retriever.retrieved_pages == (1,)  # b.pdf has one page; nothing from a.pdf


def test_item_error_counts_as_miss_and_the_run_continues() -> None:
    report = service(llm=FlakyLLM(fail_on="Question: How many attention heads")).run(GOLDEN, FILES)
    failed = report.results[0]
    assert failed.status is None
    assert failed.error is not None and "connection dropped" in failed.error
    assert report.results[1].status is AnswerStatus.ANSWERED
    assert report.metrics["citation_validity"] == pytest.approx(2 / 3)


def test_unknown_document_is_an_item_error() -> None:
    golden = GoldenSet(docs=["samples/a.pdf"], items=[GoldenItem("q?", "missing.pdf", (1,), False)])
    result = service().run(golden, {"samples/a.pdf": b"%PDF-a"}).results[0]
    assert result.error is not None and "missing.pdf" in result.error


def test_parse_golden_reads_items() -> None:
    golden = parse_golden(
        """
docs: [samples/a.pdf]
items:
  - {question: "Q1?", doc: a.pdf, expected_pages: [2, 3]}
  - {question: "Q2?", out_of_scope: true}
"""
    )
    assert golden.docs == ["samples/a.pdf"]
    assert golden.items == [
        GoldenItem("Q1?", "a.pdf", (2, 3), False),
        GoldenItem("Q2?", None, (), True),
    ]


@pytest.mark.parametrize(
    "item",
    [
        '{question: "Q?", doc: a.pdf}',  # in scope but no expected pages
        '{question: "Q?", out_of_scope: true, expected_pages: [1]}',  # both
        "{doc: a.pdf, expected_pages: [1]}",  # no question
    ],
)
def test_parse_golden_rejects_malformed_items(item: str) -> None:
    with pytest.raises(GoldenSetError):
        parse_golden(f"docs: [samples/a.pdf]\nitems:\n  - {item}\n")


def test_parse_golden_reports_broken_yaml_as_value_error() -> None:
    with pytest.raises(GoldenSetError, match="not valid YAML"):
        parse_golden("docs: [a.pdf\n")


def test_parse_golden_rejects_docs_sharing_a_filename() -> None:
    # Items name docs by filename, so two docs with one name would be ambiguous.
    with pytest.raises(GoldenSetError, match=r"paper.pdf"):
        parse_golden("docs: [a/paper.pdf, b/paper.pdf]\nitems: []\n")


def test_latency_does_not_include_the_extra_retrieval_for_hit_at_k() -> None:
    """Only the ask itself is timed; eval's own retrieve (for hit@k) is not."""
    now = [0.0]

    class SlowEmbedder(HashEmbedder):
        def embed_query(self, text: str) -> list[float]:
            now[0] += 0.1  # 100 ms per query embedding
            return super().embed_query(text)

    store, emb = InMemoryStore(), SlowEmbedder()
    ingest = IngestService(
        loader=BytesLoader(),
        embedder=emb,
        store=store,
        chunking=ChunkingConfig(chunk_size=50, overlap=5, min_fragment=2),
    )
    ask = AskService(embedder=emb, store=store, llm=FakeLLM(), top_k=4, score_threshold=0.1)
    svc = EvalService(ingest=ingest, ask=ask, top_k=4, clock=lambda: now[0])
    golden = GoldenSet(docs=["samples/a.pdf"], items=[GOLDEN.items[0]])
    (result,) = svc.run(golden, {"samples/a.pdf": b"%PDF-a"}).results
    assert result.latency_ms == pytest.approx(100.0)  # one embedding, not two
