"""VectorStorePort with an embedded Chroma PersistentClient (cosine; score = 1 - distance)."""

import functools
from collections.abc import Callable, Sequence
from itertools import batched
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import ChromaError, NotFoundError

from rag.core.models import Chunk, Document, DocumentExistsError, RetrievedChunk, StoreError
from rag.core.ports import Vector
from rag.core.retrieval import cosine

_EMBEDDER_KEY = "embedder"


def _store_errors[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Raw Chroma failures (locked or corrupt SQLite, bad filters) become StoreError, so
    every entrypoint handles them like any other RagError."""

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return fn(*args, **kwargs)
        except ChromaError as exc:
            raise StoreError(f"Vector store error: {exc}") from exc

    return wrapper


class ChromaStore:
    def __init__(self, path: Path, collection: str, embedder_id: str) -> None:
        try:
            self._client = chromadb.PersistentClient(
                path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
            )
            self._col = self._open(collection, embedder_id)
        except ChromaError as exc:
            raise StoreError(f"Cannot open the Chroma store at {path}: {exc}") from exc

    def _open(self, name: str, embedder_id: str) -> Any:
        """Vectors from different embedders are not comparable, so one collection holds one
        embedder's vectors. The embedder is recorded at creation and checked on every open."""
        try:
            col = self._client.get_collection(name=name, embedding_function=None)
        except NotFoundError:
            return self._client.create_collection(
                name=name,
                configuration={"hnsw": {"space": "cosine"}},
                metadata={_EMBEDDER_KEY: embedder_id},
                embedding_function=None,  # vectors always come from EmbedderPort
            )
        stored = (col.metadata or {}).get(_EMBEDDER_KEY)
        if stored != embedder_id:
            raise StoreError(
                f"Collection '{name}' holds vectors from embedder '{stored}', not "
                f"'{embedder_id}'. Use another RAG_COLLECTION or RAG_CHROMA_PATH, "
                "or delete the store and re-ingest."
            )
        return col

    @_store_errors
    def add(self, doc: Document, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors differ in length")
        # Chroma silently ignores existing ids, so refuse instead of mixing old and new chunks.
        # A failure part-way through the batches is cleaned up by IngestService (D-11).
        if self.has_doc(doc.doc_id):
            raise DocumentExistsError(f"Document {doc.doc_id} is already stored")
        rows = list(zip(chunks, vectors, strict=True))
        # list_docs and get_doc read a Document from its chunk 0, so chunk 0 goes in the last
        # batch: a Document becomes visible only once all its chunks are stored.
        rows.sort(key=lambda row: row[0].chunk_index == 0)  # stable: others keep their order
        for part in batched(rows, self._client.get_max_batch_size()):
            embeddings: list[Sequence[float]] = [v for _, v in part]
            self._col.add(
                ids=[_id(c) for c, _ in part],
                embeddings=embeddings,
                documents=[c.text for c, _ in part],
                metadatas=[
                    {
                        "doc_id": c.doc_id,
                        "filename": c.filename,
                        "page": c.page,
                        "chunk_index": c.chunk_index,
                        # Document fields, read back from each doc's chunk 0 by list_docs.
                        "page_count": doc.page_count,
                        "chunk_count": len(chunks),
                    }
                    for c, _ in part
                ],
            )

    @_store_errors
    def has_doc(self, doc_id: str) -> bool:
        return bool(self._col.get(where={"doc_id": doc_id}, limit=1, include=[])["ids"])

    @_store_errors
    def search(self, vector: Vector, k: int, doc_id: str | None = None) -> list[RetrievedChunk]:
        if self._col.count() == 0:
            return []
        query: list[Sequence[float]] = [vector]
        res = self._col.query(
            query_embeddings=query,
            n_results=k,
            where={"doc_id": doc_id} if doc_id else None,
            include=["documents", "metadatas", "distances"],
        )
        docs = (res["documents"] or [[]])[0]
        metas = (res["metadatas"] or [[]])[0]
        dists = (res["distances"] or [[]])[0]
        return [
            RetrievedChunk(chunk=_chunk(text, meta), score=1.0 - dist)
            for text, meta, dist in zip(docs, metas, dists, strict=True)
        ]

    @_store_errors
    def score_chunks(self, vector: Vector, chunks: Sequence[Chunk]) -> list[RetrievedChunk]:
        if not chunks:
            return []  # Chroma's get() with no ids returns the whole collection
        res = self._col.get(ids=[_id(c) for c in chunks], include=["embeddings"])
        embeddings = res["embeddings"] if res["embeddings"] is not None else []
        stored = dict(zip(res["ids"], embeddings, strict=True))
        return [
            RetrievedChunk(chunk=c, score=cosine(vector, [float(x) for x in stored[_id(c)]]))
            for c in chunks
            if _id(c) in stored
        ]

    @_store_errors
    def all_chunks(self) -> list[Chunk]:
        res = self._col.get(include=["documents", "metadatas"])
        return [
            _chunk(text, meta)
            for text, meta in zip(res["documents"] or [], res["metadatas"] or [], strict=True)
        ]

    @_store_errors
    def delete_doc(self, doc_id: str) -> int:
        ids = self._col.get(where={"doc_id": doc_id}, include=[])["ids"]
        if ids:
            self._col.delete(ids=ids)
        return len(ids)

    @_store_errors
    def get_doc(self, doc_id: str) -> Document | None:
        docs = self._aggregate(where={"doc_id": doc_id})
        return docs[0] if docs else None

    @_store_errors
    def list_docs(self) -> list[Document]:
        return self._aggregate(where=None)

    def _aggregate(self, where: Any) -> list[Document]:
        """One Document per doc, rebuilt from the metadata of its chunk 0."""
        first: dict[str, Any] = {"chunk_index": 0}
        flt = {"$and": [first, where]} if where else first
        metas = self._col.get(where=flt, include=["metadatas"])["metadatas"] or []
        return [
            Document(
                doc_id=str(m["doc_id"]),
                filename=str(m["filename"]),
                page_count=int(m["page_count"]),
                chunk_count=int(m["chunk_count"]),
            )
            for m in metas
        ]


def _id(chunk: Chunk) -> str:
    return f"{chunk.doc_id}:{chunk.chunk_index}"


def _chunk(text: str, meta: Any) -> Chunk:
    return Chunk(
        doc_id=str(meta["doc_id"]),
        filename=str(meta["filename"]),
        page=int(meta["page"]),
        chunk_index=int(meta["chunk_index"]),
        text=text,
    )
