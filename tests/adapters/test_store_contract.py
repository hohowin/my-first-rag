"""One contract, every VectorStorePort implementation."""

from pathlib import Path

import pytest

from rag.adapters.fakes import HashEmbedder
from rag.core.models import Document, DocumentExistsError, StoreError
from rag.core.ports import VectorStorePort
from tests.helpers import DOC_A, DOC_B, seed_doc

EMB = HashEmbedder(dim=64)


def pages(*texts: str) -> dict[int, str]:
    return {i + 1: t for i, t in enumerate(texts)}


def test_has_doc(store: VectorStorePort) -> None:
    assert not store.has_doc(DOC_A)
    seed_doc(store, DOC_A, pages("alpha beta"), EMB)
    assert store.has_doc(DOC_A)


def test_search_orders_by_score_and_round_trips_metadata(store: VectorStorePort) -> None:
    seed_doc(store, DOC_A, pages("red apple fruit", "blue ocean water", "green apple tree"), EMB)
    hits = store.search(EMB.embed_query("red apple fruit"), k=3)
    assert hits[0].chunk.text == "red apple fruit"
    assert hits[0].score == pytest.approx(1.0, abs=1e-4)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    top = hits[0].chunk
    assert (top.doc_id, top.filename, top.page, top.chunk_index) == (DOC_A, "a.pdf", 1, 0)


def test_search_respects_k(store: VectorStorePort) -> None:
    seed_doc(store, DOC_A, pages(*(f"text {i}" for i in range(6))), EMB)
    assert len(store.search(EMB.embed_query("text"), k=4)) == 4


def test_search_filters_by_doc_id(store: VectorStorePort) -> None:
    seed_doc(store, DOC_A, pages("shared words here"), EMB)
    seed_doc(store, DOC_B, pages("shared words here too"), EMB)
    hits = store.search(EMB.embed_query("shared words"), k=5, doc_id=DOC_B)
    assert {h.chunk.doc_id for h in hits} == {DOC_B}


def test_score_chunks_returns_cosine_in_input_order(store: VectorStorePort) -> None:
    seed_doc(store, DOC_A, pages("red apple fruit", "blue ocean water"), EMB)
    query = EMB.embed_query("blue ocean water")
    by_text = {h.chunk.text: h for h in store.search(query, k=2)}
    wanted = [by_text["blue ocean water"].chunk, by_text["red apple fruit"].chunk]
    scored = store.score_chunks(query, wanted)
    assert [s.chunk for s in scored] == wanted
    assert scored[0].score == pytest.approx(1.0, abs=1e-4)
    assert scored[1].score == pytest.approx(by_text["red apple fruit"].score, abs=1e-4)


def test_score_chunks_skips_chunks_not_stored(store: VectorStorePort) -> None:
    seed_doc(store, DOC_A, pages("alpha beta"), EMB)
    (stored,) = store.search(EMB.embed_query("alpha"), k=1)
    gone = stored.chunk.model_copy(update={"doc_id": DOC_B})
    query = EMB.embed_query("alpha")
    assert [s.chunk for s in store.score_chunks(query, [gone, stored.chunk])] == [stored.chunk]
    assert store.score_chunks(query, []) == []


def test_all_chunks_returns_every_stored_chunk(store: VectorStorePort) -> None:
    assert store.all_chunks() == []
    seed_doc(store, DOC_A, pages("alpha", "beta"), EMB)
    seed_doc(store, DOC_B, pages("gamma"), EMB)
    found = sorted(store.all_chunks(), key=lambda c: (c.doc_id, c.chunk_index))
    assert [(c.doc_id, c.page, c.chunk_index, c.text) for c in found] == [
        (DOC_A, 1, 0, "alpha"),
        (DOC_A, 2, 1, "beta"),
        (DOC_B, 1, 0, "gamma"),
    ]
    assert found[0].filename == "a.pdf"


def test_delete_doc_removes_only_that_doc(store: VectorStorePort) -> None:
    seed_doc(store, DOC_A, pages("one", "two"), EMB)
    seed_doc(store, DOC_B, pages("three"), EMB)
    assert store.delete_doc(DOC_A) == 2
    assert not store.has_doc(DOC_A)
    assert store.has_doc(DOC_B)
    assert store.delete_doc(DOC_A) == 0


def test_add_existing_doc_raises_and_keeps_original(store: VectorStorePort) -> None:
    seed_doc(store, DOC_A, pages("original text", "second chunk"), EMB)
    with pytest.raises(DocumentExistsError):
        seed_doc(store, DOC_A, pages("replacement"), EMB)
    hits = store.search(EMB.embed_query("original text"), k=5)
    assert sorted(h.chunk.text for h in hits) == ["original text", "second chunk"]


def test_search_on_empty_store_returns_nothing(store: VectorStorePort) -> None:
    assert store.search(EMB.embed_query("anything"), k=4) == []


@pytest.mark.integration
@pytest.mark.integration
def test_chroma_lists_a_document_only_once_all_its_chunks_are_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rag.adapters.store_chroma import ChromaStore

    store = ChromaStore(path=tmp_path / "chroma", collection="test", embedder_id=EMB.model_id)
    monkeypatch.setattr(store._client, "get_max_batch_size", lambda: 2)
    real_add = store._col.add
    seen: list[list[Document]] = []

    def add(*args: object, **kwargs: object) -> None:
        real_add(*args, **kwargs)
        seen.append(store.list_docs())

    monkeypatch.setattr(store._col, "add", add)
    seed_doc(store, DOC_A, pages("one", "two", "three", "four", "five"), EMB)
    assert [len(docs) for docs in seen] == [0, 0, 1]  # 3 batches; visible after the last


def test_chroma_refuses_a_different_embedder(tmp_path: Path) -> None:
    from rag.adapters.store_chroma import ChromaStore

    ChromaStore(path=tmp_path / "c", collection="test", embedder_id="model-a")
    ChromaStore(path=tmp_path / "c", collection="test", embedder_id="model-a")  # same is fine
    with pytest.raises(StoreError, match="model-a"):
        ChromaStore(path=tmp_path / "c", collection="test", embedder_id="model-b")


def test_list_docs_aggregates_chunk_metadata(store: VectorStorePort) -> None:
    assert store.list_docs() == []
    seed_doc(store, DOC_B, pages("x", "y", "z"), EMB)
    seed_doc(store, DOC_A, pages("one", "two"), EMB)
    assert sorted(store.list_docs(), key=lambda d: d.doc_id) == [
        Document(doc_id=DOC_A, filename="a.pdf", page_count=2, chunk_count=2),
        Document(doc_id=DOC_B, filename="b.pdf", page_count=3, chunk_count=3),
    ]


def test_list_docs_forgets_deleted_documents(store: VectorStorePort) -> None:
    seed_doc(store, DOC_A, pages("one"), EMB)
    seed_doc(store, DOC_B, pages("two"), EMB)
    store.delete_doc(DOC_A)
    assert [d.doc_id for d in store.list_docs()] == [DOC_B]


def test_get_doc_returns_one_document_or_none(store: VectorStorePort) -> None:
    seed_doc(store, DOC_A, pages("one", "two"), EMB)
    assert store.get_doc(DOC_A) == Document(
        doc_id=DOC_A, filename="a.pdf", page_count=2, chunk_count=2
    )
    assert store.get_doc(DOC_B) is None


@pytest.mark.integration
def test_chroma_failures_surface_as_store_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chromadb.errors import InternalError

    from rag.adapters.store_chroma import ChromaStore

    store = ChromaStore(path=tmp_path / "c", collection="test", embedder_id=EMB.model_id)

    def broken(*args: object, **kwargs: object) -> None:
        raise InternalError("database is locked")

    monkeypatch.setattr(store._col, "get", broken)
    with pytest.raises(StoreError, match="database is locked"):
        store.list_docs()
