"""Shared test builders."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pymupdf

from rag.adapters.fakes import HashEmbedder
from rag.config import Settings
from rag.core.models import Chunk, Document, RetrievedChunk
from rag.core.ports import EmbedderPort, VectorStorePort

DOC_A, DOC_B = "a" * 64, "b" * 64
FIXTURES = Path(__file__).parent / "fixtures"


def make_pdf(texts: list[str], **save_kwargs: object) -> bytes:
    """One PDF page per text."""
    doc = pymupdf.open()
    for text in texts:
        doc.new_page().insert_text((72, 72), text)
    data: bytes = doc.tobytes(**save_kwargs)
    return data


def seed_doc(
    store: VectorStorePort,
    doc_id: str,
    pages: dict[int, str],
    embedder: EmbedderPort | None = None,
) -> Document:
    """Store one chunk per {page: text} entry under `doc_id` (filename '<first char>.pdf')."""
    emb = embedder or HashEmbedder()
    filename = f"{doc_id[0]}.pdf"
    chunks = [
        Chunk(doc_id=doc_id, filename=filename, page=p, chunk_index=i, text=t)
        for i, (p, t) in enumerate(pages.items())
    ]
    doc = Document(doc_id=doc_id, filename=filename, page_count=len(pages), chunk_count=len(chunks))
    store.add(doc, chunks, emb.embed_documents([c.text for c in chunks]))
    return doc


def make_chunk(**overrides: object) -> Chunk:
    fields: dict[str, object] = {
        "doc_id": DOC_A,
        "filename": "paper.pdf",
        "page": 1,
        "chunk_index": 0,
        "text": "hello",
    }
    return Chunk.model_validate(fields | overrides)


def retrieved(page: int, score: float = 0.8, **overrides: object) -> RetrievedChunk:
    return RetrievedChunk(chunk=make_chunk(page=page, chunk_index=page, **overrides), score=score)


def isolated_settings(**overrides: Any) -> Settings:
    """Settings isolated from the developer's .env.local."""
    return Settings(_env_file=None, **overrides)


def refuse_connections(client: object, method: str, monkeypatch: Any) -> None:
    """Make an ollama client method fail like a stopped server, without the ~2.5 s a real
    refused localhost connection takes on Windows."""
    import httpx

    def refused(*args: object, **kwargs: object) -> None:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(client, method, refused)


class ScriptedKeywordIndex:
    """KeywordIndexPort double: returns a fixed ranking (filtered by doc_id) and records calls."""

    def __init__(self, ranking: Sequence[Chunk] = ()) -> None:
        self.ranking = list(ranking)
        self.calls: list[tuple[str, int, str | None]] = []

    def search(self, query: str, k: int, doc_id: str | None = None) -> list[Chunk]:
        self.calls.append((query, k, doc_id))
        return [c for c in self.ranking if doc_id is None or c.doc_id == doc_id][:k]


def ocr_tessdata() -> Path:
    """The configured language-file folder (RAG_TESSDATA or the default), or skip the test
    when it has no eng.traineddata: the files are not committed (README "Scanned PDFs")."""
    path = isolated_settings().tessdata.resolve()
    if not (path / "eng.traineddata").is_file():
        import pytest

        pytest.skip(f"no eng.traineddata in {path}")
    return path
