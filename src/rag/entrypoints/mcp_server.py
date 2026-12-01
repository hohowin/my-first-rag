"""MCP server over stdio (FR-24, UC-10): the CLI's use cases as tools for Claude Code.

stdout carries JSON-RPC only. `bootstrap.build()` sends logs and spans to `RAG_LOG_DIR`
before any service runs, and nothing in this module prints.

A RagError becomes a ToolError carrying the CLI's message, so the client sees the same
words as the CLI and the server keeps serving. Any other exception is a crash: the SDK
logs it and withholds its text from the client.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

from rag.bootstrap import Container, build
from rag.core.models import Answer, RagError, short_id
from rag.entrypoints.messages import ingest_message
from rag.services.ingest import Duplicate


class DocumentInfo(BaseModel):
    filename: str
    doc_id: str  # short id; any 8+ character prefix is accepted where a doc is named
    pages: int
    chunks: int


class CitationInfo(BaseModel):
    page: int
    files: list[str]  # the source files with that page; empty when the citation is invalid
    valid: bool  # False: the page was not among the retrieved chunks


class SourceInfo(BaseModel):
    filename: str
    page: int
    score: float  # cosine similarity
    text: str  # chunk text, returned as data for the caller to check the answer against


class AskResult(BaseModel):
    status: str  # ANSWERED | NOT_FOUND | UNVERIFIED
    answer: str
    reason: str | None  # set only when status is NOT_FOUND
    citations: list[CitationInfo]
    sources: list[SourceInfo]


class IngestResult(BaseModel):
    status: str  # indexed | duplicate
    message: str  # the CLI's summary line
    doc_id: str  # short id


@contextmanager
def _tool_errors() -> Iterator[None]:
    try:
        yield
    except RagError as exc:
        raise ToolError(str(exc)) from exc


def _ask_result(answer: Answer) -> AskResult:
    def files(page: int) -> list[str]:
        return sorted({s.chunk.filename for s in answer.sources if s.chunk.page == page})

    return AskResult(
        status=answer.status.value,
        answer=answer.text,
        reason=answer.reason.value if answer.reason else None,
        citations=[
            CitationInfo(page=c.page, files=files(c.page), valid=c.valid) for c in answer.citations
        ],
        sources=[
            SourceInfo(
                filename=s.chunk.filename, page=s.chunk.page, score=s.score, text=s.chunk.text
            )
            for s in answer.sources
        ],
    )


def _pdf_path(path: str) -> Path:
    """Any local file path (single local user, D-01; Open Question 12); IngestService checks
    that it is a PDF, as for the CLI. Relative paths resolve against the working directory."""
    file = Path(path).expanduser().resolve()
    if not file.exists():
        raise ToolError(f"File not found: {file}")
    if not file.is_file():
        raise ToolError(f"Not a file: {file}")
    return file


def create_server(container: Container) -> MCPServer:
    server = MCPServer(
        "rag",
        instructions="Questions answered only from the user's indexed PDFs, with page citations.",
    )

    @server.tool(name="list", description="List the PDFs indexed in the local RAG store.")
    def list_documents() -> list[DocumentInfo]:
        return [
            DocumentInfo(
                filename=d.filename,
                doc_id=short_id(d.doc_id),
                pages=d.page_count,
                chunks=d.chunk_count,
            )
            for d in container.library.list()
        ]

    @server.tool(
        name="ask",
        description=(
            "Answer a question from the indexed PDFs only, citing pages as [p. N]. "
            "status NOT_FOUND means the documents do not contain the answer. "
            "doc optionally restricts the search to one document (doc_id or its first 8+ "
            "characters, as shown by list)."
        ),
    )
    def ask(question: str, doc: str | None = None) -> AskResult:
        with _tool_errors():
            container.health("ask")  # Ollama can stop mid-session (US-010)
            stream = container.ask.ask(question, doc_id=doc)
            for _ in stream:  # the answer is graded once the stream is consumed
                pass
            return _ask_result(stream.answer)

    @server.tool(
        name="ingest",
        description=(
            "Index a local PDF file by path so `ask` can answer from it. Text-based PDFs only; "
            "indexing the same file again is a no-op."
        ),
    )
    def ingest(path: str) -> IngestResult:
        with _tool_errors():
            file = _pdf_path(path)
            container.health("ingest")
            try:
                container.ingest.check_size(file.stat().st_size)  # before reading it all
                data = file.read_bytes()
            except OSError as exc:  # locked, no permission, or deleted since the check
                raise ToolError(f"Cannot read {file}: {exc.strerror}") from exc
            result = container.ingest.ingest(data, file.name)
            return IngestResult(
                status="duplicate" if isinstance(result, Duplicate) else "indexed",
                message=ingest_message(file.name, result)[1],
                doc_id=short_id(result.doc_id),
            )

    return server


def main() -> None:
    create_server(build()).run("stdio")


if __name__ == "__main__":
    main()
