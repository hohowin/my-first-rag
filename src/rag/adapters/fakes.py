"""Deterministic in-process adapters for tests and RAG_ADAPTERS=fake. No network, no GPU."""

import hashlib
import math
import re
from collections.abc import Iterator, Sequence

from rag.core.models import AnswerStatus, Chunk, Document, DocumentExistsError, RetrievedChunk
from rag.core.ports import Vector
from rag.core.retrieval import chunk_key, cosine, tokenize

_CONTEXT_PAGE = re.compile(r'page="(\d+)"')  # loose on purpose: the snapshot pins the format


class HashEmbedder:
    """Bag-of-words hashing embedder: texts sharing words get similar vectors."""

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim
        self.model_id = f"hash-{dim}"

    def _embed(self, text: str) -> Vector:
        vec = [0.0] * self.dim
        for word in tokenize(text):
            h = int.from_bytes(hashlib.sha256(word.encode()).digest()[:8], "big")
            vec[h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> Vector:
        return self._embed(text)


class InMemoryStore:
    """VectorStorePort in a dict. Same contract as the Chroma adapter."""

    def __init__(self) -> None:
        self._rows: dict[str, list[tuple[Chunk, Vector]]] = {}
        self._docs: dict[str, Document] = {}

    def add(self, doc: Document, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors differ in length")
        if self.has_doc(doc.doc_id):
            raise DocumentExistsError(f"Document {doc.doc_id} is already stored")
        self._rows[doc.doc_id] = list(zip(chunks, vectors, strict=True))
        self._docs[doc.doc_id] = doc.model_copy(update={"chunk_count": len(chunks)})

    def has_doc(self, doc_id: str) -> bool:
        return doc_id in self._rows

    def search(self, vector: Vector, k: int, doc_id: str | None = None) -> list[RetrievedChunk]:
        rows = (
            self._rows.get(doc_id, [])
            if doc_id
            else [r for rows in self._rows.values() for r in rows]
        )
        scored = [RetrievedChunk(chunk=c, score=cosine(vector, v)) for c, v in rows]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]

    def score_chunks(self, vector: Vector, chunks: Sequence[Chunk]) -> list[RetrievedChunk]:
        rows = {chunk_key(c): (c, v) for rows in self._rows.values() for c, v in rows}
        found = [rows[k] for k in map(chunk_key, chunks) if k in rows]
        return [RetrievedChunk(chunk=c, score=cosine(vector, v)) for c, v in found]

    def all_chunks(self) -> list[Chunk]:
        return [c for rows in self._rows.values() for c, _ in rows]

    def delete_doc(self, doc_id: str) -> int:
        self._docs.pop(doc_id, None)
        return len(self._rows.pop(doc_id, []))

    def get_doc(self, doc_id: str) -> Document | None:
        return self._docs.get(doc_id)

    def list_docs(self) -> list[Document]:
        return list(self._docs.values())


class FakeLLM:
    """Canned answer citing the first <context page="N"> it receives; NOT_FOUND if none."""

    def stream(self, system: str, prompt: str) -> Iterator[str]:
        m = _CONTEXT_PAGE.search(prompt)
        if not m:
            yield AnswerStatus.NOT_FOUND
            return
        answer = f"According to the document, the answer is on this page [p. {m.group(1)}]."
        for word in answer.split(" "):
            yield word + " "
