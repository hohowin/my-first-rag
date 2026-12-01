"""Domain value objects and typed errors. Pure: no I/O."""

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

SHORT_ID_LEN = 12  # how a doc_id is displayed; always a valid prefix to paste back
MIN_PREFIX = 8  # shortest accepted prefix: delete is destructive, so no 1-4 char ids


def short_id(doc_id: str) -> str:
    return doc_id[:SHORT_ID_LEN]


Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
NonBlank = Annotated[str, StringConstraints(strip_whitespace=False, pattern=r"\S")]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Page(_Frozen):
    """Extracted text of one PDF page. `number` is 1-based."""

    number: int = Field(ge=1)
    text: str
    ocr: bool = False  # the text came from OCR, not the PDF's text layer


class Document(_Frozen):
    """One ingested PDF. `doc_id` is the SHA-256 of the file bytes."""

    doc_id: Sha256
    filename: str
    page_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    # Pages with no text layer, left out of the index. Reported by ingest only; documents
    # read back from the store leave it empty.
    skipped_pages: tuple[int, ...] = ()


class Chunk(_Frozen):
    """A slice of text from exactly one page."""

    doc_id: Sha256
    filename: str
    page: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: NonBlank


class RetrievedChunk(_Frozen):
    chunk: Chunk
    score: float  # cosine similarity, 1 - distance


class AnswerStatus(StrEnum):
    ANSWERED = "ANSWERED"
    NOT_FOUND = "NOT_FOUND"
    UNVERIFIED = "UNVERIFIED"


class Citation(_Frozen):
    """An `[p. N]` marker. Valid only if page N is among the retrieved chunks."""

    page: int = Field(ge=1)
    valid: bool


class NotFoundReason(StrEnum):
    NO_DOCUMENTS = "NO_DOCUMENTS"  # nothing is indexed
    BELOW_THRESHOLD = "BELOW_THRESHOLD"  # the retrieval gate stopped it; no LLM call
    MODEL_DECLINED = "MODEL_DECLINED"  # the LLM read the context and replied NOT_FOUND


class Answer(_Frozen):
    status: AnswerStatus
    text: str  # what to show the user
    citations: tuple[Citation, ...] = ()
    sources: tuple[RetrievedChunk, ...] = ()
    reason: NotFoundReason | None = None  # set only when status is NOT_FOUND

    @property
    def invalid_citations(self) -> tuple[Citation, ...]:
        return tuple(c for c in self.citations if not c.valid)


class RagError(Exception):
    """Base for errors the entrypoints turn into user-facing messages."""


class ScannedPdfError(RagError):
    """No page has usable text: a scan with OCR off, or OCR found nothing to read."""

    @classmethod
    def default(cls) -> "ScannedPdfError":
        return cls("This PDF appears to be scanned. Set RAG_OCR=on to read it with OCR.")

    @classmethod
    def after_ocr(cls) -> "ScannedPdfError":
        return cls("This PDF appears to be scanned, and OCR found no readable text in it.")


class PdfTooLargeError(RagError):
    """File size or page count exceeds the configured limit."""

    @classmethod
    def for_size(cls, size_bytes: int, limit_mb: int) -> "PdfTooLargeError":
        mb = size_bytes / (1024 * 1024)
        return cls(f"The file is {mb:.2f} MB; the limit is {limit_mb} MB (RAG_MAX_FILE_MB).")

    @classmethod
    def for_pages(cls, pages: int, limit: int) -> "PdfTooLargeError":
        return cls(f"The PDF has {pages} pages; the limit is {limit} pages (RAG_MAX_PAGES).")


class UnreadablePdfError(RagError):
    """Encrypted, corrupt, or otherwise unparseable PDF."""


class OllamaUnavailableError(RagError):
    """Ollama is not reachable or timed out."""

    @classmethod
    def not_running(cls) -> "OllamaUnavailableError":
        return cls("Ollama is not running — start it with `ollama serve`.")  # US-010


class ModelMissingError(RagError):
    """A configured model is not pulled in Ollama."""

    @classmethod
    def for_model(cls, name: str) -> "ModelMissingError":
        return cls(f"Model `{name}` not found — run `ollama pull {name}`.")  # US-010


class OcrUnavailableError(RagError):
    """OCR is on but a Tesseract language file is missing."""

    @classmethod
    def for_language(cls, lang: str, folder: str) -> "OcrUnavailableError":
        return cls(
            f"OCR language file `{lang}.traineddata` not found in {folder} — download it from "
            f"https://github.com/tesseract-ocr/tessdata_fast into that folder."
        )

    @classmethod
    def failed(cls, langs: list[str], folder: str) -> "OcrUnavailableError":
        files = ", ".join(f"{lang}.traineddata" for lang in langs)
        return cls(
            f"OCR could not load {files} from {folder}; a file may be damaged — download it "
            f"again from https://github.com/tesseract-ocr/tessdata_fast."
        )


class DocumentNotFoundError(RagError):
    """No Document with the given doc_id."""


class DocumentExistsError(RagError):
    """A Document with this doc_id is already stored; stores never mix old and new chunks."""


class StoreError(RagError):
    """The vector store cannot be opened or does not match the configured embedder."""


class EmptyQuestionError(RagError):
    """The question has no text to search for."""


class AmbiguousDocumentError(RagError):
    """A doc_id prefix matches more than one Document."""


def with_tag(name: str) -> str:
    """An Ollama model name with its tag: Ollama treats an untagged name as ':latest'.
    A tag follows the last '/', so a registry host:port ('myhost:5000/llama3') is not
    mistaken for one."""
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"
