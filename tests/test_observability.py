import io
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import structlog
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from rag import observability
from rag.adapters.fakes import FakeLLM, HashEmbedder, InMemoryStore
from rag.core.chunking import ChunkingConfig
from rag.core.models import Page
from rag.services.ask import AskService
from rag.services.ingest import IngestService
from tests.helpers import ScriptedKeywordIndex, isolated_settings

QUESTION = "How many attention heads are used?"
ANSWER_TEXT = "According to the document"  # FakeLLM's canned answer
PAGES = [Page(number=1, text="The model uses eight parallel attention heads in each layer.")]


class OnePageLoader:
    def load(self, data: bytes, max_pages: int) -> list[Page]:
        return PAGES


@pytest.fixture(scope="module")
def exporter() -> InMemorySpanExporter:
    """The global provider can be set once per process; reuse it if another test set it."""
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    memory = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    return memory


@pytest.fixture
def spans(exporter: InMemorySpanExporter) -> Iterator[InMemorySpanExporter]:
    exporter.clear()
    yield exporter


def services(threshold: float = 0.1, hybrid: bool = False) -> tuple[IngestService, AskService]:
    store, emb = InMemoryStore(), HashEmbedder()
    ingest = IngestService(
        loader=OnePageLoader(),
        embedder=emb,
        store=store,
        chunking=ChunkingConfig(chunk_size=50, overlap=5, min_fragment=2),
    )
    ask = AskService(
        embedder=emb,
        store=store,
        llm=FakeLLM(),
        top_k=4,
        score_threshold=threshold,
        keyword_index=ScriptedKeywordIndex() if hybrid else None,
    )
    return ingest, ask


def answered(threshold: float = 0.1, hybrid: bool = False) -> list[str]:
    ingest, ask = services(threshold, hybrid)
    ingest.ingest(b"%PDF-1", "a.pdf")
    stream = ask.ask(QUESTION)
    return list(stream)


def tree(finished: tuple[ReadableSpan, ...], root: str) -> list[str]:
    (top,) = [s for s in finished if s.name == root]
    assert top.context is not None
    return [
        s.name for s in finished if s.parent is not None and s.parent.span_id == top.context.span_id
    ]


def test_ask_spans_nest_under_one_ask_span(spans: InMemorySpanExporter) -> None:
    answered()
    finished = spans.get_finished_spans()
    assert tree(finished, "ask") == [
        "embed_query",
        "vector_search",
        "gate",
        "llm_generate",
        "validate_citations",
    ]
    (ask,) = [s for s in finished if s.name == "ask"]
    assert ask.attributes is not None and ask.attributes["rag.status"] == "ANSWERED"


def test_hybrid_ask_adds_keyword_search_and_fuse_spans(spans: InMemorySpanExporter) -> None:
    answered(hybrid=True)
    finished = spans.get_finished_spans()
    assert tree(finished, "ask") == [
        "embed_query",
        "vector_search",
        "keyword_search",
        "fuse",
        "gate",
        "llm_generate",
        "validate_citations",
    ]
    (ask,) = [s for s in finished if s.name == "ask"]
    assert ask.attributes is not None and ask.attributes["rag.retrieval"] == "hybrid"


def test_gate_refusal_ends_the_ask_span_without_an_llm_call(spans: InMemorySpanExporter) -> None:
    answered(threshold=0.99)
    finished = spans.get_finished_spans()
    assert tree(finished, "ask") == ["embed_query", "vector_search", "gate"]
    (ask,) = [s for s in finished if s.name == "ask"]
    assert ask.attributes is not None and ask.attributes["rag.reason"] == "BELOW_THRESHOLD"


def test_ingest_spans_nest_under_one_ingest_span(spans: InMemorySpanExporter) -> None:
    ingest, _ = services()
    ingest.ingest(b"%PDF-1", "a.pdf")
    assert tree(spans.get_finished_spans(), "ingest") == [
        "load_pdf",
        "chunk",
        "embed_batch",
        "store_add",
    ]


def captured_logs(debug: bool, asks: int = 1) -> list[dict[str, object]]:
    """JSON log lines from `asks` answered questions, through the real processors (so
    redaction is under test, unlike structlog.testing.capture_logs)."""
    out = io.StringIO()
    structlog.configure(
        processors=observability.log_processors(debug),
        logger_factory=structlog.PrintLoggerFactory(file=out),
        cache_logger_on_first_use=False,
    )
    try:
        for _ in range(asks):
            answered()
    finally:
        structlog.reset_defaults()
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_question_and_answer_text_are_not_logged_by_default() -> None:
    logs = captured_logs(isolated_settings().debug)
    text = json.dumps(logs)
    assert QUESTION not in text
    assert ANSWER_TEXT not in text
    done = next(e for e in logs if e["event"] == "ask.done")
    assert done["status"] == "ANSWERED"
    assert isinstance(done["request_id"], str) and done["trace_id"]


def test_debug_logs_question_and_answer_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_DEBUG", "1")
    logs = captured_logs(isolated_settings().debug)
    start = next(e for e in logs if e["event"] == "ask.start")
    assert start["question"] == QUESTION
    done = next(e for e in logs if e["event"] == "ask.done")
    assert ANSWER_TEXT in str(done["answer"])


def test_request_id_is_shared_by_one_requests_logs_and_new_per_request() -> None:
    logs = captured_logs(debug=False, asks=2)
    asks = [e["request_id"] for e in logs if str(e["event"]).startswith("ask.")]
    assert len(set(asks)) == 2  # two asks, two ids; each ask's events share one


def test_request_id_is_unbound_after_each_request() -> None:
    ingest, ask = services()
    ingest.ingest(b"%PDF-1", "a.pdf")
    assert "request_id" not in structlog.contextvars.get_contextvars()
    list(ask.ask(QUESTION))  # answered: ends when the stream ends
    assert "request_id" not in structlog.contextvars.get_contextvars()
    list(services(threshold=0.99)[1].ask(QUESTION))  # refused before any LLM call
    assert "request_id" not in structlog.contextvars.get_contextvars()


def test_unwritable_log_dir_disables_logging_instead_of_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    not_a_dir = tmp_path / "file"
    not_a_dir.write_text("x", encoding="utf-8")
    monkeypatch.setattr(observability, "_configured", False)
    try:
        observability.configure(isolated_settings(log_dir=not_a_dir))
        structlog.get_logger().info("dropped")  # must not print to stdout
        captured = capsys.readouterr()
        assert "logging disabled" in captured.err
        assert captured.out == ""
    finally:
        structlog.reset_defaults()


def test_console_exporter_writes_one_json_span_per_line(tmp_path: Path) -> None:
    processor = observability.span_processor(isolated_settings(log_dir=tmp_path))
    assert isinstance(processor, SimpleSpanProcessor)
    assert isinstance(processor.span_exporter, ConsoleSpanExporter)
    provider = TracerProvider()
    provider.add_span_processor(processor)
    with provider.get_tracer("t").start_as_current_span("hello"):
        pass
    provider.shutdown()
    lines = (tmp_path / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["name"] for line in lines] == ["hello"]


def test_otlp_exporter_is_used_when_the_endpoint_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4318")
    processor = observability.span_processor(isolated_settings(log_dir=tmp_path))
    assert isinstance(processor, BatchSpanProcessor)
    assert isinstance(processor.span_exporter, OTLPSpanExporter)
    processor.shutdown()  # type: ignore[no-untyped-call]


def test_load_pdf_span_counts_ocr_pages(spans: InMemorySpanExporter) -> None:
    class OcrLoader:
        def load(self, data: bytes, max_pages: int) -> list[Page]:
            return [PAGES[0].model_copy(update={"ocr": True}), Page(number=2, text=PAGES[0].text)]

    ingest = IngestService(
        loader=OcrLoader(),
        embedder=HashEmbedder(),
        store=InMemoryStore(),
        chunking=ChunkingConfig(chunk_size=50, overlap=5, min_fragment=2),
    )
    ingest.ingest(b"%PDF-1", "a.pdf")
    (load,) = [s for s in spans.get_finished_spans() if s.name == "load_pdf"]
    assert load.attributes is not None
    assert load.attributes["rag.ocr_pages"] == 1
