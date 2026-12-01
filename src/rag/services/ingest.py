"""Ingest use case: PDF bytes -> pages -> chunks -> embeddings -> one store write (D-11)."""

import contextlib
import hashlib
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from itertools import batched

import structlog
from opentelemetry import trace

from rag.core.chunking import ChunkingConfig, chunk
from rag.core.models import (
    Chunk,
    Document,
    DocumentExistsError,
    PdfTooLargeError,
    ScannedPdfError,
    UnreadablePdfError,
)
from rag.core.pdf_checks import has_pdf_header, looks_scanned, textless_pages
from rag.core.ports import EmbedderPort, PdfLoaderPort, Vector, VectorStorePort

ProgressFn = Callable[[int, int], None]  # (chunks embedded so far, total chunks)

tracer = trace.get_tracer(__name__)
log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class Duplicate:
    """These exact bytes are already indexed; nothing was loaded or written."""

    doc_id: str


class IngestService:
    def __init__(
        self,
        loader: PdfLoaderPort,
        embedder: EmbedderPort,
        store: VectorStorePort,
        chunking: ChunkingConfig,
        max_file_mb: int = 50,
        max_pages: int = 500,
        embed_batch: int = 32,
        ocr: bool = False,
    ) -> None:
        self._loader = loader
        self._embedder = embedder
        self._store = store
        self._chunking = chunking
        self._max_file_mb = max_file_mb
        self._max_pages = max_pages
        self._embed_batch = embed_batch
        self._ocr = ocr  # only changes the message when no page has text

    def check_size(self, size_bytes: int) -> None:
        """Callers holding a file path call this before reading it into memory."""
        if size_bytes > self._max_file_mb * 1024 * 1024:
            raise PdfTooLargeError.for_size(size_bytes, self._max_file_mb)

    def ingest(
        self, data: bytes, filename: str, on_progress: ProgressFn | None = None
    ) -> Document | Duplicate:
        with (
            structlog.contextvars.bound_contextvars(request_id=uuid.uuid4().hex),
            tracer.start_as_current_span("ingest", attributes={"rag.bytes": len(data)}) as span,
        ):
            try:
                result = self._ingest(data, filename, on_progress)
            except Exception as exc:
                log.warning(
                    "ingest.failed", filename=filename, error=f"{type(exc).__name__}: {exc}"
                )
                raise
            if isinstance(result, Duplicate):
                span.set_attribute("rag.duplicate", True)
                log.info("ingest.duplicate", filename=filename, doc_id=result.doc_id)
            else:
                log.info(
                    "ingest.done",
                    filename=filename,
                    doc_id=result.doc_id,
                    pages=result.page_count,
                    chunks=result.chunk_count,
                    skipped_pages=list(result.skipped_pages),
                )
        return result

    def _ingest(
        self, data: bytes, filename: str, on_progress: ProgressFn | None
    ) -> Document | Duplicate:
        self.check_size(len(data))  # before hashing or parsing anything
        if not has_pdf_header(data):
            raise UnreadablePdfError("The file is not a readable PDF.")
        doc_id = hashlib.sha256(data).hexdigest()
        trace.get_current_span().set_attribute("rag.doc_id", doc_id)  # the `ingest` span
        if self._store.has_doc(doc_id):
            return Duplicate(doc_id=doc_id)

        with tracer.start_as_current_span("load_pdf") as load:
            pages = self._loader.load(data, max_pages=self._max_pages)
            load.set_attribute("rag.pages", len(pages))
            load.set_attribute("rag.ocr_pages", sum(p.ocr for p in pages))
        # Pages without a text layer are skipped and reported, not indexed (US-008).
        if looks_scanned(pages):
            raise ScannedPdfError.after_ocr() if self._ocr else ScannedPdfError.default()
        skipped = textless_pages(pages)
        skip = set(skipped)
        text_pages = [p for p in pages if p.number not in skip]
        with tracer.start_as_current_span("chunk") as split:
            chunks = chunk(text_pages, self._chunking, doc_id=doc_id, filename=filename)
            split.set_attribute("rag.chunks", len(chunks))
        if not chunks:  # e.g. a PDF with no pages: never report a success that stores nothing
            raise UnreadablePdfError("The PDF contains no extractable text.")

        # Embed everything before writing, so a failure leaves the store untouched.
        vectors: list[Vector] = []
        for batch in batched(chunks, self._embed_batch):
            with tracer.start_as_current_span("embed_batch", attributes={"rag.size": len(batch)}):
                vectors.extend(self._embedder.embed_documents([c.text for c in batch]))
            if on_progress:
                on_progress(len(vectors), len(chunks))

        doc = Document(
            doc_id=doc_id,
            filename=filename,
            page_count=len(pages),
            chunk_count=len(chunks),
            skipped_pages=tuple(skipped),
        )
        with tracer.start_as_current_span("store_add"):
            try:
                self._write(doc, chunks, vectors)
            except DocumentExistsError:
                # A concurrent ingest of the same bytes finished first: same result as the
                # has_doc check above. Its copy is kept; ours was never written.
                return Duplicate(doc_id=doc_id)
        return doc

    def _write(self, doc: Document, chunks: list[Chunk], vectors: list[Vector]) -> None:
        """One store write; on failure remove whatever part of it landed (D-11, US-009)."""
        try:
            self._store.add(doc, chunks, vectors)
        except DocumentExistsError:
            raise  # someone else's complete copy is stored: never delete it
        except Exception:
            # A failing cleanup must not mask the original error.
            with contextlib.suppress(Exception):
                self._store.delete_doc(doc.doc_id)
            raise
