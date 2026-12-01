"""MCP server (FR-24, UC-10): tools in-process, and a clean stdio transport in a subprocess."""

import asyncio
import json
import os
import re
import subprocess
import sys
import threading
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp.types import LATEST_PROTOCOL_VERSION

from rag.adapters.fakes import FakeLLM, HashEmbedder, InMemoryStore
from rag.adapters.pdf_pymupdf import PyMuPdfLoader
from rag.bootstrap import Command, Container
from rag.core.models import Document, OllamaUnavailableError, short_id
from rag.entrypoints.mcp_server import create_server
from rag.services.ask import AskService
from rag.services.eval import EvalService
from rag.services.ingest import IngestService
from rag.services.library import LibraryService
from tests.helpers import FIXTURES, isolated_settings


def fake_container(health: Callable[[Command], None] | None = None) -> Container:
    """Fake adapters in memory (no Chroma import), with the app's chunking and size limits;
    a low gate suits the hash embedder."""
    s = isolated_settings(adapters="fake")
    store, emb = InMemoryStore(), HashEmbedder()
    ingest = IngestService(
        loader=PyMuPdfLoader(),
        embedder=emb,
        store=store,
        chunking=s.chunking,
        max_file_mb=s.max_file_mb,
        max_pages=s.max_pages,
    )
    ask = AskService(embedder=emb, store=store, llm=FakeLLM(), top_k=s.top_k, score_threshold=0.3)
    return Container(
        ingest=ingest,
        ask=ask,
        library=LibraryService(store),
        eval=EvalService(ingest=ingest, ask=ask, top_k=s.top_k),
        health=health or (lambda command: None),
    )


def indexed(
    health: Callable[[Command], None] | None = None,
) -> tuple[Container, Document]:
    container = fake_container(health)
    doc = container.ingest.ingest((FIXTURES / "text.pdf").read_bytes(), "text.pdf")
    assert isinstance(doc, Document)
    return container, doc


def run[T](coro: Coroutine[Any, Any, T]) -> T:
    """asyncio.run on a fresh thread: pytest-playwright leaves an event loop running on the
    main thread when the e2e tests share the session."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def _calls(container: Container, calls: list[tuple[str, dict[str, Any]]]) -> list[Any]:
    async with Client(create_server(container)) as client:
        return [await client.call_tool(tool, args) for tool, args in calls]


def calls(container: Container, *calls_: tuple[str, dict[str, Any]]) -> list[Any]:
    """Several tool calls on one connection; raw results, errors included."""
    return run(_calls(container, list(calls_)))


def call(container: Container, tool: str, args: dict[str, Any]) -> Any:
    """One successful tool call's structured content."""
    (result,) = calls(container, (tool, args))
    assert not result.is_error, result.content
    return result.structured_content


def error_text(result: Any) -> str:
    """The tool error's message, without the SDK's "Error executing tool <name>: " prefix
    (the CLI adds "Error: " the same way)."""
    assert result.is_error
    text = "".join(c.text for c in result.content)
    prefix, sep, message = text.partition(": ")
    assert sep and prefix.startswith("Error executing tool"), text
    return message


# ---------- list ----------


def test_list_returns_each_indexed_document() -> None:
    container, doc = indexed()
    assert call(container, "list", {}) == {
        "result": [
            {
                "filename": "text.pdf",
                "doc_id": short_id(doc.doc_id),
                "pages": doc.page_count,
                "chunks": doc.chunk_count,
            }
        ]
    }


def test_list_on_an_empty_store_returns_no_documents() -> None:
    assert call(fake_container(), "list", {}) == {"result": []}


# ---------- ask ----------

IN_SCOPE = "Do we evaluate on ImageNet, CIFAR-100 and COCO?"  # text.pdf page 2


def test_ask_answers_with_citations_and_sources() -> None:
    container, _ = indexed()
    result = call(container, "ask", {"question": IN_SCOPE})
    assert result["status"] == "ANSWERED"
    assert result["reason"] is None
    assert result["citations"] == [{"page": 2, "files": ["text.pdf"], "valid": True}]
    assert "[p. 2]" in result["answer"]
    top = result["sources"][0]
    assert (top["filename"], top["page"]) == ("text.pdf", 2)
    assert "ImageNet" in top["text"]  # chunk text is returned as data
    assert top["score"] >= 0.3


def test_ask_out_of_scope_is_not_found_with_its_reason() -> None:
    container, _ = indexed()
    result = call(container, "ask", {"question": "Capital city Peru?"})
    assert result["status"] == "NOT_FOUND"
    assert result["reason"] == "BELOW_THRESHOLD"
    assert result["answer"] == "No relevant content found in your documents"
    assert result["citations"] == [] and result["sources"] == []


def test_ask_accepts_a_doc_id_prefix() -> None:
    container, doc = indexed()
    result = call(container, "ask", {"question": IN_SCOPE, "doc": doc.doc_id[:8]})
    assert result["status"] == "ANSWERED"


def test_unknown_doc_is_a_tool_error_with_the_cli_message() -> None:
    container, _ = indexed()
    (result,) = calls(container, ("ask", {"question": IN_SCOPE, "doc": "deadbeef"}))
    assert error_text(result) == "Document not found: deadbeef"


def test_ask_rejects_a_blank_question() -> None:
    container, _ = indexed()
    (result,) = calls(container, ("ask", {"question": "   "}))
    assert error_text(result) == "The question is empty."


def test_ollama_down_is_a_tool_error_and_the_server_keeps_serving() -> None:
    down = [OllamaUnavailableError.not_running()]  # raised by the first health check only

    def health(command: Command) -> None:
        if down:
            raise down.pop()

    container, _ = indexed(health)
    first, second = calls(
        container, ("ask", {"question": IN_SCOPE}), ("ask", {"question": IN_SCOPE})
    )
    assert error_text(first) == str(OllamaUnavailableError.not_running())
    assert not second.is_error


# ---------- ingest ----------


def test_ingest_indexes_a_pdf_then_reports_a_duplicate() -> None:
    container = fake_container()
    first, second = calls(container, *[("ingest", {"path": str(FIXTURES / "text.pdf")})] * 2)
    assert first.structured_content["status"] == "indexed"
    assert first.structured_content["message"].startswith("Indexed text.pdf: ")
    assert second.structured_content["status"] == "duplicate"
    assert "already indexed" in second.structured_content["message"]
    assert [d.filename for d in container.library.list()] == ["text.pdf"]


def test_ingest_resolves_a_relative_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(FIXTURES)
    assert call(fake_container(), "ingest", {"path": "text.pdf"})["status"] == "indexed"


def scanned(tmp_path: Path) -> Path:
    return FIXTURES / "scanned.pdf"


def missing(tmp_path: Path) -> Path:
    return tmp_path / "missing.pdf"


def not_a_pdf(tmp_path: Path) -> Path:
    (path := tmp_path / "notes.pdf").write_text("not a pdf", encoding="utf-8")
    return path


def folder(tmp_path: Path) -> Path:
    (path := tmp_path / "papers").mkdir()
    return path


@pytest.mark.parametrize(
    ("make_path", "expected"),
    [
        (scanned, "This PDF appears to be scanned. Set RAG_OCR=on to read it with OCR."),
        (missing, "File not found: "),
        (not_a_pdf, "The file is not a readable PDF."),  # the service's header check
        (folder, "Not a file: "),
    ],
)
def test_ingest_errors_are_tool_errors(
    tmp_path: Path, make_path: Callable[[Path], Path], expected: str
) -> None:
    (result,) = calls(fake_container(), ("ingest", {"path": str(make_path(tmp_path))}))
    assert error_text(result).startswith(expected)


def test_ingest_unreadable_file_is_a_tool_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "locked.pdf"
    path.write_bytes((FIXTURES / "text.pdf").read_bytes())

    def locked(self: Path) -> bytes:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "read_bytes", locked)
    (result,) = calls(fake_container(), ("ingest", {"path": str(path)}))
    assert error_text(result) == f"Cannot read {path}: Permission denied"


# ---------- stdio transport in a real subprocess ----------


def rpc(id_: int | None, method: str, params: dict[str, Any] | None = None) -> str:
    message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if id_ is not None:
        message["id"] = id_
    if params is not None:
        message["params"] = params
    return json.dumps(message) + "\n"


INIT = {
    "protocolVersion": LATEST_PROTOCOL_VERSION,
    "capabilities": {},
    "clientInfo": {"name": "test", "version": "0"},
}


@pytest.mark.integration
def test_stdout_carries_only_json_rpc(tmp_path: Path) -> None:
    # Seed a real (fake-embedder) Chroma store, then serve it from a fresh process.
    from rag.bootstrap import build

    settings = isolated_settings(
        adapters="fake", chroma_path=tmp_path / "chroma", log_dir=tmp_path / "logs"
    )
    build(settings).ingest.ingest((FIXTURES / "text.pdf").read_bytes(), "text.pdf")
    # A broken xref makes MuPDF repair the file and record warnings while ingesting.
    damaged = tmp_path / "damaged.pdf"
    data = (FIXTURES / "text.pdf").read_bytes()
    damaged.write_bytes(re.sub(rb"xref.*?trailer", b"trailer", data, flags=re.S))

    env = {
        **os.environ,
        "RAG_ADAPTERS": "fake",
        "RAG_CHROMA_PATH": str(tmp_path / "chroma"),
        "RAG_LOG_DIR": str(tmp_path / "logs"),
    }
    requests = "".join(
        [
            rpc(1, "initialize", INIT),
            rpc(None, "notifications/initialized"),
            rpc(2, "tools/list"),
            rpc(3, "tools/call", {"name": "list", "arguments": {}}),
            rpc(4, "tools/call", {"name": "ingest", "arguments": {"path": str(damaged)}}),
        ]
    )
    proc = subprocess.Popen(
        [sys.executable, "-m", "rag.entrypoints.mcp_server"],
        cwd=tmp_path,  # no developer .env.local
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    assert proc.stdin is not None and proc.stdout is not None
    watchdog = threading.Timer(120, proc.kill)  # a hung server fails the test, not the run
    watchdog.start()
    proc.stdin.write(requests)
    proc.stdin.flush()
    lines: list[str] = []
    pending = {3, 4}
    try:
        while pending:  # read until both tool calls are answered, then close stdin to stop
            line = proc.stdout.readline()
            assert line, f"server exited early: {proc.stderr.read() if proc.stderr else ''}"
            lines.append(line)
            pending.discard(json.loads(line).get("id"))
        proc.stdin.close()
        rest, _ = proc.communicate(timeout=30)
    finally:
        watchdog.cancel()
        proc.kill()
    lines += [line for line in rest.splitlines() if line.strip()]

    messages = [json.loads(line) for line in lines]  # any log line fails here
    assert all(m.get("jsonrpc") == "2.0" for m in messages)
    (listed,) = [m for m in messages if m.get("id") == 3]
    (doc,) = listed["result"]["structuredContent"]["result"]
    assert doc["filename"] == "text.pdf"
    (ingested,) = [m for m in messages if m.get("id") == 4]
    assert ingested["result"]["structuredContent"]["status"] == "indexed"
