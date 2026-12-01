"""Composition root: wires real or fake adapters (RAG_ADAPTERS) into services.

`fake` swaps only what needs Ollama (embedder, LLM; no health check). PDF parsing and the
Chroma store stay real: both are local and deterministic. The store refuses to mix
embedders, so fake vectors cannot leak into a real collection.

Heavy adapters (Chroma ~2 s to import, PyMuPDF) are imported inside build(), so the health
check and `--help` stay fast.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Literal

from rag.adapters.fakes import FakeLLM, HashEmbedder
from rag.config import Settings
from rag.core.ports import EmbedderPort, LLMPort
from rag.services.ask import AskService
from rag.services.eval import EvalService
from rag.services.health import check_health
from rag.services.ingest import IngestService
from rag.services.library import LibraryService

Command = Literal["ingest", "ask", "eval"]  # eval ingests the golden docs, then asks


@dataclass(frozen=True)
class Container:
    ingest: IngestService
    ask: AskService
    library: LibraryService
    eval: EvalService
    # Call before each ingest/ask: Ollama can stop mid-session (US-010).
    health: Callable[[Command], None]


def required_models(settings: Settings, command: Command) -> list[str]:
    """Ingest only embeds; ask (and eval) embeds the question and generates."""
    if command == "ingest":
        return [settings.embed_model]
    return sorted({settings.embed_model, settings.llm_model})


def health(settings: Settings, command: Command) -> None:
    """Fail fast: raises OcrUnavailableError, OllamaUnavailableError or ModelMissingError.
    Fake mode skips Ollama but not OCR: it still parses real PDFs."""
    if settings.ocr and command != "ask":
        from rag.adapters.pdf_pymupdf import check_ocr_languages

        check_ocr_languages(settings.tessdata, settings.ocr_langs)
    if settings.adapters == "fake":
        return
    from rag.adapters.ollama_server import OllamaModelServer

    check_health(OllamaModelServer(host=settings.ollama_host), required_models(settings, command))


def build(settings: Settings | None = None) -> Container:
    from rag import observability  # the OTel SDK is not needed by --help or health
    from rag.adapters.keyword_bm25 import Bm25Index
    from rag.adapters.pdf_pymupdf import PyMuPdfLoader
    from rag.adapters.store_chroma import ChromaStore

    s = settings or Settings()
    observability.configure(s)  # once per process; later calls are no-ops
    embedder: EmbedderPort
    llm: LLMPort
    if s.adapters == "fake":
        embedder, llm = HashEmbedder(), FakeLLM()
    else:
        from rag.adapters.embed_ollama import OllamaEmbedder
        from rag.adapters.llm_ollama import OllamaLLM

        embedder = OllamaEmbedder(host=s.ollama_host, model=s.embed_model, on_cpu=s.embed_on_cpu)
        llm = OllamaLLM(
            host=s.ollama_host, model=s.llm_model, num_ctx=s.num_ctx, temperature=s.temperature
        )
    store = ChromaStore(path=s.chroma_path, collection=s.collection, embedder_id=embedder.model_id)
    ingest = IngestService(
        loader=PyMuPdfLoader(s.ocr_langs if s.ocr else (), s.tessdata),
        embedder=embedder,
        store=store,
        chunking=s.chunking,
        max_file_mb=s.max_file_mb,
        max_pages=s.max_pages,
        ocr=s.ocr,
    )
    ask = AskService(
        embedder=embedder,
        store=store,
        llm=llm,
        top_k=s.top_k,
        score_threshold=s.score_threshold,
        keyword_index=Bm25Index(store) if s.retrieval == "hybrid" else None,
        candidates=s.hybrid_candidates,
    )
    return Container(
        ingest=ingest,
        ask=ask,
        library=LibraryService(store),
        eval=EvalService(ingest=ingest, ask=ask, top_k=s.top_k),
        health=partial(health, s),
    )
