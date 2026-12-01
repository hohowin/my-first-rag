"""Ports the domain needs from the outside world. Adapters implement them."""

from collections.abc import Iterator, Sequence
from typing import Protocol

from rag.core.models import Chunk, Document, Page, RetrievedChunk

Vector = list[float]


class PdfLoaderPort(Protocol):
    def load(self, data: bytes, max_pages: int) -> list[Page]:
        """Extract one Page per PDF page. Raises UnreadablePdfError, and PdfTooLargeError
        before extracting any text when the PDF has more than `max_pages` pages."""
        ...


class EmbedderPort(Protocol):
    # Identifies the vector space; a store refuses vectors from a different embedder.
    @property
    def model_id(self) -> str: ...

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        """Embed chunk texts for indexing. Raises OllamaUnavailableError, ModelMissingError."""
        ...

    def embed_query(self, text: str) -> Vector:
        """Embed a question for retrieval."""
        ...


class ModelServerPort(Protocol):
    def available_models(self) -> set[str]:
        """Names of the pulled models. Raises OllamaUnavailableError if unreachable."""
        ...


class LLMPort(Protocol):
    def stream(self, system: str, prompt: str) -> Iterator[str]:
        """Yield answer tokens. Raises OllamaUnavailableError, ModelMissingError."""
        ...


class KeywordIndexPort(Protocol):
    def search(self, query: str, k: int, doc_id: str | None = None) -> list[Chunk]:
        """Top-k stored chunks by keyword relevance, best first. Carries no score: keyword
        scores are not comparable with cosine, so callers fuse by rank."""
        ...


class VectorStorePort(Protocol):
    def add(self, doc: Document, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        """Store all chunks of a new Document. Raises DocumentExistsError if `doc.doc_id` is
        already stored. May fail part-way; the caller cleans up with delete_doc."""
        ...

    def has_doc(self, doc_id: str) -> bool: ...

    def search(self, vector: Vector, k: int, doc_id: str | None = None) -> list[RetrievedChunk]:
        """Top-k chunks by cosine similarity, best first."""
        ...

    def score_chunks(self, vector: Vector, chunks: Sequence[Chunk]) -> list[RetrievedChunk]:
        """Cosine similarity of `vector` to each given chunk, in input order. Chunks are
        matched by (doc_id, chunk_index); ones not stored are skipped."""
        ...

    def all_chunks(self) -> list[Chunk]:
        """Every stored chunk, in no particular order (to build a keyword index)."""
        ...

    def delete_doc(self, doc_id: str) -> int:
        """Remove every chunk of `doc_id`; returns how many were removed."""
        ...

    def get_doc(self, doc_id: str) -> Document | None:
        """One stored Document by full doc_id, or None."""
        ...

    def list_docs(self) -> list[Document]:
        """Every stored Document, in no particular order."""
        ...
