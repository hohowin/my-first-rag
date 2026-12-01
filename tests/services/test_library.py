import pytest

from rag.adapters.fakes import InMemoryStore
from rag.core.models import AmbiguousDocumentError, DocumentNotFoundError
from rag.services.library import LibraryService, resolve_doc_id
from tests.helpers import DOC_A, DOC_B, seed_doc

DOC_A2 = "a" * 12 + "b" * 52  # shares a 12-character prefix with DOC_A


def make() -> tuple[LibraryService, InMemoryStore]:
    store = InMemoryStore()
    seed_doc(store, DOC_A, {1: "alpha", 2: "beta"})
    seed_doc(store, DOC_B, {1: "gamma"})
    return LibraryService(store), store


def test_list_returns_documents_with_counts() -> None:
    lib, _ = make()
    docs = lib.list()
    assert [(d.filename, d.page_count, d.chunk_count) for d in docs] == [
        ("a.pdf", 2, 2),
        ("b.pdf", 1, 1),
    ]


def test_resolve_full_id_and_unique_prefix() -> None:
    _, store = make()
    assert resolve_doc_id(store, DOC_B).doc_id == DOC_B
    assert resolve_doc_id(store, DOC_B[:12]).doc_id == DOC_B
    assert resolve_doc_id(store, DOC_B[:12].upper()).filename == "b.pdf"


@pytest.mark.parametrize("ref", ["c" * 12, "c" * 64, "nothex!!"])
def test_resolve_unknown_raises_not_found(ref: str) -> None:
    _, store = make()
    with pytest.raises(DocumentNotFoundError, match="Document not found"):
        resolve_doc_id(store, ref)


def test_resolve_rejects_prefixes_shorter_than_8() -> None:
    _, store = make()
    with pytest.raises(DocumentNotFoundError, match="at least 8"):
        resolve_doc_id(store, DOC_B[:7])


def test_resolve_ambiguous_prefix_raises() -> None:
    _, store = make()
    seed_doc(store, DOC_A2, {1: "other"})
    with pytest.raises(AmbiguousDocumentError, match="2 documents"):
        resolve_doc_id(store, DOC_A[:12])
    assert resolve_doc_id(store, DOC_A).doc_id == DOC_A  # the full id still works


def test_delete_by_prefix_removes_all_chunks() -> None:
    lib, store = make()
    deleted = lib.delete(DOC_A[:12])
    assert deleted.doc_id == DOC_A
    assert deleted.chunk_count == 2
    assert not store.has_doc(DOC_A)
    assert [d.doc_id for d in lib.list()] == [DOC_B]


def test_delete_unknown_raises_not_found() -> None:
    lib, _ = make()
    with pytest.raises(DocumentNotFoundError):
        lib.delete("c" * 12)
