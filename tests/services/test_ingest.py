import hashlib
from collections.abc import Sequence

import pytest

from rag.adapters.fakes import HashEmbedder, InMemoryStore
from rag.core.chunking import ChunkingConfig
from rag.core.models import (
    Chunk,
    Document,
    DocumentExistsError,
    OllamaUnavailableError,
    Page,
    PdfTooLargeError,
    ScannedPdfError,
    UnreadablePdfError,
)
from rag.core.ports import Vector
from rag.services.ingest import Duplicate, IngestService

PDF_BYTES = b"%PDF-fake-bytes"
CFG = ChunkingConfig(chunk_size=20, overlap=4, min_fragment=2)


class StaticLoader:
    """Honours the PdfLoaderPort contract: refuses more than max_pages."""

    def __init__(self, pages: list[Page]) -> None:
        self.pages = pages
        self.loads = 0

    def load(self, data: bytes, max_pages: int) -> list[Page]:
        self.loads += 1
        if len(self.pages) > max_pages:
            raise PdfTooLargeError.for_pages(len(self.pages), max_pages)
        return self.pages


class SpyStore(InMemoryStore):
    def __init__(self) -> None:
        super().__init__()
        self.add_calls = 0

    def add(self, doc: Document, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        self.add_calls += 1
        super().add(doc, chunks, vectors)


class FailingEmbedder(HashEmbedder):
    """Raises on the Nth embed_documents call."""

    def __init__(self, fail_on: int) -> None:
        super().__init__()
        self.calls, self.fail_on = 0, fail_on

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        self.calls += 1
        if self.calls == self.fail_on:
            raise OllamaUnavailableError("down")
        return super().embed_documents(texts)


def pages(n: int) -> list[Page]:
    return [
        Page(number=i, text=" ".join(f"page{i} word{j}." for j in range(30)))
        for i in range(1, n + 1)
    ]


def make(
    embedder: HashEmbedder | None = None,
    n_pages: int = 3,
    loader: StaticLoader | None = None,
    store: SpyStore | None = None,
    max_file_mb: int = 50,
    max_pages: int = 500,
    ocr: bool = False,
) -> tuple[IngestService, SpyStore]:
    store = store if store is not None else SpyStore()
    svc = IngestService(
        loader=loader or StaticLoader(pages(n_pages)),
        embedder=embedder or HashEmbedder(),
        store=store,
        chunking=CFG,
        max_file_mb=max_file_mb,
        max_pages=max_pages,
        embed_batch=4,
        ocr=ocr,
    )
    return svc, store


def new_doc(result: Document | Duplicate) -> Document:
    assert isinstance(result, Document)
    return result


def test_ingest_returns_document_and_stores_chunks_with_metadata() -> None:
    svc, store = make()
    doc = new_doc(svc.ingest(PDF_BYTES, "paper.pdf"))

    assert doc.doc_id == hashlib.sha256(PDF_BYTES).hexdigest()
    assert doc.filename == "paper.pdf"
    assert doc.page_count == 3
    assert doc.chunk_count > 3
    assert store.has_doc(doc.doc_id)

    hits = store.search(HashEmbedder().embed_query("page2 word5"), k=doc.chunk_count)
    assert len(hits) == doc.chunk_count
    for h in hits:
        assert h.chunk.doc_id == doc.doc_id
        assert h.chunk.filename == "paper.pdf"
    assert sorted(h.chunk.chunk_index for h in hits) == list(range(doc.chunk_count))
    assert hits[0].chunk.page == 2


def test_all_chunks_are_written_in_one_add_call() -> None:
    svc, store = make()
    svc.ingest(PDF_BYTES, "paper.pdf")
    assert store.add_calls == 1


def test_duplicate_bytes_under_new_name_return_duplicate_without_loading() -> None:
    loader = StaticLoader(pages(2))
    svc, store = make(loader=loader)
    first = svc.ingest(PDF_BYTES, "paper.pdf")
    again = svc.ingest(PDF_BYTES, "renamed.pdf")
    assert isinstance(first, Document)
    assert again == Duplicate(doc_id=first.doc_id)
    assert (loader.loads, store.add_calls) == (1, 1)


def test_atomic_embed_failure_mid_way_leaves_nothing_stored() -> None:
    svc, store = make(embedder=FailingEmbedder(fail_on=2))
    with pytest.raises(OllamaUnavailableError):
        svc.ingest(PDF_BYTES, "paper.pdf")
    assert not store.has_doc(hashlib.sha256(PDF_BYTES).hexdigest())
    assert store.add_calls == 0


def test_progress_reports_every_batch_up_to_total() -> None:
    svc, _ = make()
    seen: list[tuple[int, int]] = []
    doc = new_doc(svc.ingest(PDF_BYTES, "paper.pdf", on_progress=lambda d, t: seen.append((d, t))))
    assert seen[-1] == (doc.chunk_count, doc.chunk_count)
    assert [d for d, _ in seen] == sorted(d for d, _ in seen)
    assert len(seen) == -(-doc.chunk_count // 4)  # one call per batch of 4


class FailingAddStore(SpyStore):
    """Writes part of the chunks, then fails, like a store that dies mid-batch."""

    def __init__(self, error: Exception, partial: bool) -> None:
        super().__init__()
        self.error, self.partial = error, partial
        self.deleted: list[str] = []

    def add(self, doc: Document, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        if self.partial:  # write one chunk first, like a store that dies mid-batch
            super().add(doc, chunks[:1], vectors[:1])
        else:
            self.add_calls += 1
        raise self.error

    def delete_doc(self, doc_id: str) -> int:
        self.deleted.append(doc_id)
        return super().delete_doc(doc_id)


def test_atomic_failed_add_triggers_delete_doc_cleanup() -> None:
    store = FailingAddStore(RuntimeError("disk full"), partial=True)
    svc, _ = make(n_pages=2, store=store)
    with pytest.raises(RuntimeError, match="disk full"):
        svc.ingest(PDF_BYTES, "paper.pdf")
    doc_id = hashlib.sha256(PDF_BYTES).hexdigest()
    assert store.deleted == [doc_id]
    assert not store.has_doc(doc_id)


def test_concurrent_ingest_of_the_same_file_is_reported_as_duplicate() -> None:
    # A concurrent ingest stored the same doc between has_doc and add: keep it, and tell
    # the user it is already indexed instead of showing an error.
    store = FailingAddStore(DocumentExistsError("already stored"), partial=False)
    svc, _ = make(n_pages=2, store=store)
    result = svc.ingest(PDF_BYTES, "paper.pdf")
    assert result == Duplicate(doc_id=hashlib.sha256(PDF_BYTES).hexdigest())
    assert store.deleted == []


def test_limits_file_size_is_checked_before_loading() -> None:
    loader = StaticLoader(pages(1))
    svc, store = make(loader=loader, max_file_mb=1)
    with pytest.raises(PdfTooLargeError, match="limit is 1 MB"):
        svc.ingest(b"x" * (1024 * 1024 + 1), "big.pdf")
    assert loader.loads == 0
    assert store.add_calls == 0


def test_limits_page_count_is_enforced_by_the_loader() -> None:
    svc, store = make(loader=StaticLoader(pages(14)), max_pages=5)
    with pytest.raises(PdfTooLargeError, match="14 pages; the limit is 5"):
        svc.ingest(PDF_BYTES, "long.pdf")
    assert store.add_calls == 0


def test_limits_scanned_pdf_is_rejected_without_writes() -> None:
    blank = [Page(number=i, text="") for i in (1, 2, 3)]
    svc, store = make(loader=StaticLoader(blank))
    with pytest.raises(ScannedPdfError, match=r"appears to be scanned\. Set RAG_OCR=on"):
        svc.ingest(PDF_BYTES, "scan.pdf")
    assert store.add_calls == 0


def test_scanned_pdf_with_ocr_on_says_ocr_found_no_text() -> None:
    blank = [Page(number=i, text="") for i in (1, 2, 3)]
    svc, store = make(loader=StaticLoader(blank), ocr=True)
    with pytest.raises(ScannedPdfError, match="OCR found no readable text"):
        svc.ingest(PDF_BYTES, "scan.pdf")
    assert store.add_calls == 0


def test_pages_without_text_are_skipped_and_reported() -> None:
    mixed = pages(5)
    mixed[1] = Page(number=2, text="")  # image-only page
    mixed[3] = Page(number=4, text=" \n ")
    mixed[4] = Page(number=5, text="Part II")  # short, but real text: kept
    svc, store = make(loader=StaticLoader(mixed))
    doc = svc.ingest(PDF_BYTES, "mixed.pdf")
    assert isinstance(doc, Document)
    assert doc.page_count == 5
    assert doc.skipped_pages == (2, 4)
    stored = {c.chunk.page for c in store.search(HashEmbedder().embed_query("page"), 50)}
    assert stored == {1, 3, 5}


def test_pdf_with_only_stamped_page_numbers_is_rejected_as_scanned() -> None:
    stamped = [Page(number=i, text=f"- {i} -") for i in (1, 2, 3)]
    svc, store = make(loader=StaticLoader(stamped))
    with pytest.raises(ScannedPdfError):
        svc.ingest(PDF_BYTES, "scan.pdf")
    assert store.add_calls == 0


def test_a_pdf_with_text_on_every_page_skips_nothing() -> None:
    svc, _ = make()
    doc = svc.ingest(PDF_BYTES, "a.pdf")
    assert isinstance(doc, Document) and doc.skipped_pages == ()


def test_mostly_textless_pdf_is_still_ingested() -> None:
    mixed = [Page(number=i, text="") for i in range(1, 10)] + pages(10)[9:]
    svc, _ = make(loader=StaticLoader(mixed))
    doc = svc.ingest(PDF_BYTES, "slides.pdf")
    assert isinstance(doc, Document) and doc.skipped_pages == tuple(range(1, 10))


def test_limits_size_can_be_checked_before_reading_the_file() -> None:
    svc, _ = make(loader=StaticLoader(pages(1)), max_file_mb=1)
    svc.check_size(1024 * 1024)  # exactly at the limit is fine
    with pytest.raises(PdfTooLargeError, match="limit is 1 MB"):
        svc.check_size(1024 * 1024 + 1)


def test_pdf_without_any_text_is_an_error_not_an_empty_success() -> None:
    svc, store = make(loader=StaticLoader([]))
    with pytest.raises(UnreadablePdfError, match="no extractable text"):
        svc.ingest(PDF_BYTES, "empty.pdf")
    assert store.add_calls == 0


def test_non_pdf_bytes_are_rejected_before_hashing_or_loading() -> None:
    loader = StaticLoader(pages(1))
    svc, store = make(loader=loader)
    with pytest.raises(UnreadablePdfError, match="not a readable PDF"):
        svc.ingest(b"just some text", "notes.txt")
    assert (loader.loads, store.add_calls) == (0, 0)
