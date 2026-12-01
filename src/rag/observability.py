"""Structured logs (structlog, JSON lines) and OTel traces (FR-16, D-16).

Services log and trace through the structlog and OTel APIs; until `configure` runs, spans
are no-ops. `bootstrap.build` calls `configure`; the first call in a process wins.

Output goes to files under `RAG_LOG_DIR` (default data/logs), not the terminal, so CLI
answers stay readable:
- rag.log       one JSON object per log event, with request_id, trace_id and span_id
- traces.jsonl  one JSON span per line (the console exporter, pointed at a file)
When OTEL_EXPORTER_OTLP_ENDPOINT is set, spans go to that collector instead.

Question and answer text is logged only with RAG_DEBUG=1 (D-15): services always pass it,
and `redact_text` drops it here.
"""

import logging
import os
import sys
import threading
from typing import TextIO

import structlog
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from structlog.typing import EventDict, Processor, WrappedLogger

from rag.config import Settings

SERVICE_NAME = "my-first-rag"
SENSITIVE_KEYS = frozenset({"question", "answer"})

_lock = threading.Lock()
_configured = False


def _drop(_: WrappedLogger, __: str, ___: EventDict) -> EventDict:
    raise structlog.DropEvent


def redact_text(_: WrappedLogger, __: str, event: EventDict) -> EventDict:
    for key in SENSITIVE_KEYS & event.keys():
        del event[key]
    return event


def add_trace_ids(_: WrappedLogger, __: str, event: EventDict) -> EventDict:
    """Link each log line to the span it was written in."""
    ctx = trace.get_current_span().get_span_context()
    if ctx.is_valid:
        event["trace_id"] = format(ctx.trace_id, "032x")
        event["span_id"] = format(ctx.span_id, "016x")
    return event


def log_processors(debug: bool) -> list[Processor]:
    return [
        structlog.contextvars.merge_contextvars,  # request_id
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        add_trace_ids,
        *([] if debug else [redact_text]),
        structlog.processors.format_exc_info,
        structlog.processors.JSONRenderer(),
    ]


def _open(settings: Settings, name: str) -> TextIO:
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    # Line-buffered so a crash or Ctrl+C keeps everything written so far.
    return (settings.log_dir / name).open("a", encoding="utf-8", buffering=1)


def _one_line(span: ReadableSpan) -> str:
    return f"{span.to_json(indent=None)}\n"


def span_processor(settings: Settings) -> SpanProcessor:
    """OTLP in the background when a collector is configured; else a cheap local file write."""
    if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        # Imported only when used; reads the endpoint and headers from OTEL_* env vars.
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        return BatchSpanProcessor(OTLPSpanExporter())
    file = _open(settings, "traces.jsonl")
    return SimpleSpanProcessor(ConsoleSpanExporter(out=file, formatter=_one_line))


def configure(settings: Settings) -> None:
    """Idempotent: the first call in a process wins (the OTel provider can be set once)."""
    global _configured
    with _lock:
        if _configured:
            return
        _configured = True  # one attempt per process, even when it falls back below

    try:
        log_file = _open(settings, "rag.log")
        processor = span_processor(settings)
    except OSError as exc:
        # Telemetry must never stop the app: e.g. a read-only checkout or a bad RAG_LOG_DIR.
        print(
            f"Warning: logging disabled; cannot write to {settings.log_dir}: {exc}", file=sys.stderr
        )
        structlog.configure(processors=[_drop], cache_logger_on_first_use=False)
        return

    level = logging.DEBUG if settings.debug else logging.INFO
    structlog.configure(
        processors=log_processors(settings.debug),
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(file=log_file),
        # Module-level loggers would otherwise freeze this config on first use.
        cache_logger_on_first_use=False,
    )

    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))
    provider.add_span_processor(processor)
    trace.set_tracer_provider(provider)  # flushed and shut down at exit by the SDK
