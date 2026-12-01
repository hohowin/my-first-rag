"""Ask use case (D-08, D-12): embed -> top-k -> gate -> grounded prompt -> stream -> validate.

Hybrid retrieval (FR-21) is on when a keyword index is given: the dense and keyword
candidates are fused by rank (RRF) and cut to top-k. Every fused chunk carries its cosine
score and the best vector hit is always kept, so the gate means the same thing in both
modes.

Tracing: one `ask` span per question. When the LLM is called, the span stays open while
the answer streams, so `llm_generate` and `validate_citations` nest under it; it ends when
the stream is consumed, fails or is abandoned.
"""

import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import structlog
from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

from rag.core.grounding import build_prompt, passes_gate, validate_citations
from rag.core.models import (
    Answer,
    AnswerStatus,
    Chunk,
    EmptyQuestionError,
    NotFoundReason,
    RetrievedChunk,
)
from rag.core.ports import EmbedderPort, KeywordIndexPort, LLMPort, Vector, VectorStorePort
from rag.core.retrieval import chunk_key, hybrid_top_k
from rag.services.library import resolve_doc_id

NO_DOCUMENTS = "No documents indexed"
NO_RELEVANT_CONTENT = "No relevant content found in your documents"

tracer = trace.get_tracer(__name__)
log = structlog.get_logger(__name__)


def _record_error(span: Span, exc: Exception) -> None:
    span.record_exception(exc)
    span.set_status(Status(StatusCode.ERROR, type(exc).__name__))


@contextmanager
def _child(parent: Span | None, name: str) -> Iterator[None]:
    """A child span started explicitly, not made current: it can stay open across the
    stream's yields without leaking into the caller's context."""
    if parent is None:
        yield
        return
    span = tracer.start_span(name, context=trace.set_span_in_context(parent))
    try:
        yield
    except Exception as exc:
        _record_error(span, exc)
        raise
    finally:
        span.end()


def _end(span: Span, request_id: str, outcome: Answer | Exception) -> None:
    """The one place an ask ends: record the outcome, log it, end the span."""
    with (
        structlog.contextvars.bound_contextvars(request_id=request_id),
        trace.use_span(span, end_on_exit=True),
    ):
        if isinstance(outcome, Exception):
            _record_error(span, outcome)
            log.warning("ask.failed", error=f"{type(outcome).__name__}: {outcome}")
            return
        answer = outcome
        pages = [c.page for c in answer.citations]
        span.set_attribute("rag.status", answer.status.value)
        span.set_attribute("rag.citations", len(pages))
        if answer.reason is not None:
            span.set_attribute("rag.reason", answer.reason.value)
        log.info(
            "ask.done",
            status=answer.status.value,
            reason=answer.reason.value if answer.reason else None,
            sources=len(answer.sources),
            cited_pages=pages,
            invalid_citations=list(answer.invalid_citations),
            answer=answer.text,  # dropped unless RAG_DEBUG=1
        )


class AnswerStream:
    """Single-use token stream. `answer` is the graded result once the stream is fully
    consumed; an abandoned or failed stream reports UNVERIFIED.

    `sources` are the chunks given to the LLM (they cleared the gate); `retrieved` is the
    raw top-k before the gate, for evaluation."""

    def __init__(
        self,
        sources: Sequence[RetrievedChunk],
        tokens: Iterator[str],
        answer: Answer | None = None,
        retrieved: Sequence[RetrievedChunk] = (),
        trace_end: tuple[Span, str] | None = None,
    ) -> None:
        self.sources = tuple(sources)
        self.retrieved = tuple(retrieved)
        self._tokens = tokens
        self._parts: list[str] = []
        self._started = False
        self._answer = answer
        self._trace_end = trace_end  # the open `ask` span and its request_id

    @classmethod
    def done(cls, answer: Answer, retrieved: Sequence[RetrievedChunk] = ()) -> "AnswerStream":
        """A result known without calling the LLM; streams its text once."""
        return cls(answer.sources, iter([answer.text]), answer=answer, retrieved=retrieved)

    def __iter__(self) -> Iterator[str]:
        if self._started:
            raise RuntimeError("An AnswerStream can be iterated only once")
        self._started = True
        span = self._trace_end[0] if self._trace_end else None
        error: Exception | None = None
        try:
            with _child(span, "llm_generate"):
                for token in self._tokens:
                    self._parts.append(token)
                    yield token
            if self._answer is None:
                with _child(span, "validate_citations"):
                    self._answer = _grade("".join(self._parts), self.sources)
        except Exception as exc:
            error = exc
            raise
        finally:
            if self._trace_end is not None:
                # UNVERIFIED if abandoned mid-stream
                _end(*self._trace_end, error if error is not None else self.answer)

    @property
    def answer(self) -> Answer:
        if self._answer is not None:
            return self._answer
        return Answer(
            status=AnswerStatus.UNVERIFIED, text="".join(self._parts), sources=self.sources
        )


def _grade(text: str, sources: Sequence[RetrievedChunk]) -> Answer:
    answer = validate_citations(text, sources)
    if answer.reason is NotFoundReason.MODEL_DECLINED:
        # The model streamed the bare token; give every UI the same readable message.
        return answer.model_copy(update={"text": NO_RELEVANT_CONTENT})
    return answer


def _not_found(reason: NotFoundReason, text: str) -> Answer:
    return Answer(status=AnswerStatus.NOT_FOUND, text=text, reason=reason)


class AskService:
    def __init__(
        self,
        embedder: EmbedderPort,
        store: VectorStorePort,
        llm: LLMPort,
        top_k: int,
        score_threshold: float,
        keyword_index: KeywordIndexPort | None = None,
        candidates: int | None = None,
    ) -> None:
        """`candidates` is how many chunks each retriever returns for fusion (default
        top_k); used only with a keyword index."""
        self._embedder = embedder
        self._store = store
        self._llm = llm
        self._top_k = top_k
        self._threshold = score_threshold
        self._keyword = keyword_index
        self._candidates = top_k if candidates is None else candidates

    @property
    def retrieval(self) -> str:
        return "vector" if self._keyword is None else "hybrid"

    def _retrieve(self, question: str, doc_id: str | None) -> list[RetrievedChunk]:
        """Raw top-k, before the score gate: by similarity, or by fused rank if hybrid."""
        if doc_id is not None:
            doc_id = resolve_doc_id(self._store, doc_id).doc_id  # full id or unique prefix
        with tracer.start_as_current_span("embed_query"):
            vector = self._embedder.embed_query(question)
        n = self._top_k if self._keyword is None else self._candidates
        with tracer.start_as_current_span("vector_search") as span:
            found = self._store.search(vector, n, doc_id)
            span.set_attribute("rag.hits", len(found))
            if found:
                span.set_attribute("rag.top_score", found[0].score)
        if self._keyword is None:
            return found
        with tracer.start_as_current_span("keyword_search") as span:
            keyword = self._keyword.search(question, n, doc_id)
            span.set_attribute("rag.hits", len(keyword))
        with tracer.start_as_current_span("fuse") as span:
            fused = self._fuse(vector, found, keyword)
            span.set_attribute("rag.hits", len(fused))
        return fused

    def _fuse(
        self, vector: Vector, found: Sequence[RetrievedChunk], keyword: Sequence[Chunk]
    ) -> list[RetrievedChunk]:
        """Fused top-k (core.retrieval.hybrid_top_k), each with its cosine score.
        Keyword-only chunks are scored by the store; any it no longer holds are dropped."""
        scored = {chunk_key(r.chunk): r for r in found}
        order = hybrid_top_k(list(scored), [chunk_key(c) for c in keyword], self._top_k)
        missing = [c for c in keyword if (key := chunk_key(c)) in order and key not in scored]
        scored |= {chunk_key(r.chunk): r for r in self._store.score_chunks(vector, missing)}
        return [scored[key] for key in order if key in scored]

    def ask(self, question: str, doc_id: str | None = None) -> AnswerStream:
        if not question.strip():  # the CLI and MCP rely on this; Streamlit also guards
            raise EmptyQuestionError("The question is empty.")
        request_id = uuid.uuid4().hex
        span = tracer.start_span(
            "ask",
            attributes={
                "rag.top_k": self._top_k,
                "rag.score_threshold": self._threshold,
                "rag.retrieval": self.retrieval,
            },
        )
        try:
            with (
                structlog.contextvars.bound_contextvars(request_id=request_id),
                trace.use_span(span, end_on_exit=False),
            ):
                log.info("ask.start", doc_id=doc_id, question=question)  # question: debug only
                hits = self._retrieve(question, doc_id)
                # The gate runs before any LLM call: weak retrieval never reaches the model,
                # and chunks that failed it are not presented as sources of anything.
                with tracer.start_as_current_span("gate") as gate:
                    refusal: Answer | None = None
                    if not hits:
                        refusal = _not_found(NotFoundReason.NO_DOCUMENTS, NO_DOCUMENTS)
                    elif not passes_gate(hits, self._threshold):
                        refusal = _not_found(NotFoundReason.BELOW_THRESHOLD, NO_RELEVANT_CONTENT)
                    gate.set_attribute("rag.passed", refusal is None)
                if refusal is not None:
                    _end(span, request_id, refusal)
                    return AnswerStream.done(refusal, retrieved=hits)
                # Only chunks that clear the gate are context; weaker ones invite off-topic
                # citations.
                sources = [s for s in hits if s.score >= self._threshold]
                prompt = build_prompt(question, sources)
                tokens = self._llm.stream(prompt.system, prompt.user)
        except Exception as exc:
            _end(span, request_id, exc)
            raise
        return AnswerStream(sources, tokens, retrieved=hits, trace_end=(span, request_id))
