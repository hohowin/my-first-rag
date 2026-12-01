"""KeywordIndexPort: an in-process BM25 index over every chunk in the vector store (FR-21).

The store stays the single source of truth. Before each search the index compares the
store's documents, as (doc_id, chunk_count) pairs, with the ones it was built from and
rebuilds on any change. This covers ingests and deletes made by another process (the CLI
while Streamlit runs) and a file re-ingested with other chunk settings. The store lists a
Document only once all its chunks are stored, so a build never caches a partial ingest.
"""

import threading

from rag.core.models import Chunk
from rag.core.ports import VectorStorePort
from rag.core.retrieval import Bm25, tokenize


class Bm25Index:
    def __init__(self, store: VectorStorePort) -> None:
        self._store = store
        self._lock = threading.Lock()  # Streamlit serves sessions on several threads
        self._built_for: frozenset[tuple[str, int]] | None = None
        self._chunks: list[Chunk] = []
        self._bm25 = Bm25([])

    def _current(self) -> tuple[list[Chunk], Bm25]:
        docs = frozenset((d.doc_id, d.chunk_count) for d in self._store.list_docs())
        with self._lock:
            if docs != self._built_for:
                self._chunks = self._store.all_chunks()
                self._bm25 = Bm25([tokenize(c.text) for c in self._chunks])
                self._built_for = docs
            return self._chunks, self._bm25

    def search(self, query: str, k: int, doc_id: str | None = None) -> list[Chunk]:
        chunks, bm25 = self._current()
        scored = [
            (score, i)
            for i, score in enumerate(bm25.scores(tokenize(query)))
            if score > 0 and (doc_id is None or chunks[i].doc_id == doc_id)
        ]
        scored.sort(key=lambda s: (-s[0], s[1]))  # ties: store order, for determinism
        return [chunks[i] for _, i in scored[:k]]
