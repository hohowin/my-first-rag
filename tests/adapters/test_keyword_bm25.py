"""BM25 keyword index over the store's chunks (FR-21)."""

from rag.adapters.fakes import HashEmbedder, InMemoryStore
from rag.adapters.keyword_bm25 import Bm25Index
from rag.core.models import Chunk
from rag.core.ports import VectorStorePort
from tests.helpers import DOC_A, DOC_B, seed_doc

EMB = HashEmbedder(dim=64)
PAPER = {
    1: "the model uses attention layers",
    2: "we decode with beam size 4 and length penalty",
    3: "label smoothing of value 0.1 is used during training",
    4: "the model is trained on the data",
}


class CountingStore(InMemoryStore):
    def __init__(self) -> None:
        super().__init__()
        self.loads = 0

    def all_chunks(self) -> list[Chunk]:
        self.loads += 1
        return super().all_chunks()


def pages_of(chunks: list[Chunk]) -> list[int]:
    return [c.page for c in chunks]


def test_exact_terms_rank_their_chunk_first(store: VectorStorePort) -> None:
    seed_doc(store, DOC_A, PAPER, EMB)
    index = Bm25Index(store)
    assert pages_of(index.search("What beam size was used for decoding?", k=2))[0] == 2
    assert pages_of(index.search("Label smoothing value?", k=2))[0] == 3


def test_only_chunks_sharing_a_term_are_returned_up_to_k(store: VectorStorePort) -> None:
    seed_doc(store, DOC_A, PAPER, EMB)
    index = Bm25Index(store)
    assert index.search("quantum chromodynamics", k=4) == []
    assert len(index.search("the model", k=1)) == 1
    assert sorted(pages_of(index.search("the model", k=4))) == [1, 4]


def test_doc_filter_restricts_results(store: VectorStorePort) -> None:
    seed_doc(store, DOC_A, PAPER, EMB)
    seed_doc(store, DOC_B, {1: "beam search in the other paper"}, EMB)
    hits = Bm25Index(store).search("beam", k=4, doc_id=DOC_B)
    assert [(c.doc_id, c.page) for c in hits] == [(DOC_B, 1)]


def test_ingest_and_delete_are_seen_by_the_next_query(store: VectorStorePort) -> None:
    index = Bm25Index(store)
    assert index.search("beam", k=4) == []  # empty store
    seed_doc(store, DOC_A, PAPER, EMB)
    assert pages_of(index.search("beam", k=4)) == [2]
    store.delete_doc(DOC_A)
    assert index.search("beam", k=4) == []


def test_reingesting_a_document_with_other_chunks_rebuilds() -> None:
    store = InMemoryStore()
    seed_doc(store, DOC_A, PAPER, EMB)
    index = Bm25Index(store)
    assert index.search("transformer", k=4) == []
    store.delete_doc(DOC_A)
    seed_doc(store, DOC_A, {1: "a transformer", 2: "rechunked"}, EMB)  # same doc_id
    assert pages_of(index.search("transformer", k=4)) == [1]


def test_the_index_is_rebuilt_only_when_the_document_set_changes() -> None:
    store = CountingStore()
    seed_doc(store, DOC_A, PAPER, EMB)
    index = Bm25Index(store)
    index.search("beam", k=4)
    index.search("label", k=4)
    assert store.loads == 1
    seed_doc(store, DOC_B, {1: "beam"}, EMB)
    index.search("beam", k=4)
    assert store.loads == 2
