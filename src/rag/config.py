"""Runtime settings. Every tunable comes from env vars prefixed RAG_ or from .env.local."""

from pathlib import Path
from typing import Any, Literal, Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag.core.chunking import ChunkingConfig
from rag.core.models import with_tag

# Gate thresholds calibrated per embedder (D-08): their cosine scales differ, so a bge-m3
# threshold would let nomic's weak matches through. Other embedders get DEFAULT_EMBED's.
DEFAULT_EMBED = "bge-m3"
CALIBRATED_THRESHOLDS = {"bge-m3:latest": 0.40, "nomic-embed-text:latest": 0.55}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env.local",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    # Ollama (D-03, D-04)
    ollama_host: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3:4b-instruct"
    embed_model: str = DEFAULT_EMBED  # English + Chinese (D-04, Task 29)
    embed_on_cpu: bool = True  # bge-m3 on a 4 GB GPU evicts the LLM (Task 27 spike)
    num_ctx: int = Field(default=8192, ge=512, le=8192)  # capped for 4 GB VRAM
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    # Chunking (FR-2). Rules live in core.chunking.ChunkingConfig; checked below.
    chunk_size: int = 400
    overlap: int = 60
    min_fragment: int = 50

    # Retrieval and grounding (FR-8, FR-9, D-08)
    top_k: int = Field(default=4, ge=1, le=20)
    # Unset: the embed_model's entry in CALIBRATED_THRESHOLDS (bge-m3 Task 29, nomic M1.5).
    score_threshold: float = Field(
        default=CALIBRATED_THRESHOLDS[with_tag(DEFAULT_EMBED)], ge=0.0, le=1.0
    )
    # Hybrid search (FR-21, D-18): BM25 + vector fused by rank; candidates per retriever.
    retrieval: Literal["vector", "hybrid"] = "hybrid"
    hybrid_candidates: int = Field(default=20, ge=1, le=100)

    # OCR for pages without usable text (FR-25, Task 31). PyMuPDF bundles Tesseract;
    # only the language files are needed: <tessdata>/<lang>.traineddata for each lang.
    ocr: bool = False  # env accepts on/off
    ocr_lang: str = Field(default="eng", pattern=r"^[A-Za-z0-9_]+(\+[A-Za-z0-9_]+)*$")
    tessdata: Path = Path("data/tessdata")

    # Ingest limits (D-11)
    max_file_mb: int = Field(default=50, gt=0)
    max_pages: int = Field(default=500, gt=0)

    # Storage
    chroma_path: Path = Path("data/chroma")
    # Chroma's collection name rule, checked here so bad config fails at load time.
    collection: str = Field(
        default="chunks", pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{1,510}[A-Za-z0-9]$"
    )

    # Wiring and observability (FR-16, D-16)
    adapters: Literal["real", "fake"] = "real"
    debug: bool = False  # 1 also logs question and answer text
    log_dir: Path = Path("data/logs")  # rag.log (JSON logs) and traces.jsonl (spans)

    @property
    def chunking(self) -> ChunkingConfig:
        return ChunkingConfig(
            chunk_size=self.chunk_size, overlap=self.overlap, min_fragment=self.min_fragment
        )

    @property
    def ocr_langs(self) -> list[str]:
        return self.ocr_lang.split("+")

    @model_validator(mode="before")
    @classmethod
    def _threshold_for_embedder(cls, data: Any) -> Any:
        if isinstance(data, dict) and "score_threshold" not in data:
            model = with_tag(str(data.get("embed_model", DEFAULT_EMBED)))
            if model in CALIBRATED_THRESHOLDS:
                return {**data, "score_threshold": CALIBRATED_THRESHOLDS[model]}
        return data

    @model_validator(mode="after")
    def _hybrid_fills_top_k(self) -> Self:
        if self.retrieval == "hybrid" and self.hybrid_candidates < self.top_k:
            raise ValueError("hybrid_candidates must be >= top_k")
        return self

    @model_validator(mode="after")
    def _chunking_is_valid(self) -> Self:
        self.chunking  # noqa: B018  # raises ValueError -> ValidationError
        return self
