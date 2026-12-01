from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag.entrypoints.cli import app
from tests.helpers import make_pdf

pytestmark = pytest.mark.integration


def ingest(runner: CliRunner, tmp_path: Path, name: str, pages: list[str]) -> None:
    pdf = tmp_path / name
    pdf.write_bytes(make_pdf(pages))
    assert runner.invoke(app, ["ingest", str(pdf)]).exit_code == 0


def test_ask_prints_cited_answer_and_sources(runner: CliRunner, tmp_path: Path) -> None:
    ingest(runner, tmp_path, "paper.pdf", ["intro text here", "benchmarks are ImageNet and COCO"])
    # The fake embedder scores word overlap, so the question shares words with page 2.
    result = runner.invoke(app, ["ask", "are the benchmarks ImageNet and COCO"])
    assert result.exit_code == 0, result.output
    assert "[p. 2]" in result.output
    assert "status: ANSWERED | cited pages: 2" in result.output
    assert "paper.pdf" in result.output


def test_unrelated_question_is_stopped_by_the_gate(runner: CliRunner, tmp_path: Path) -> None:
    ingest(runner, tmp_path, "paper.pdf", ["benchmarks are ImageNet and COCO"])
    result = runner.invoke(app, ["ask", "What is the capital of Peru?"])
    assert result.exit_code == 0, result.output
    assert "No relevant content found in your documents" in result.output
    assert "status: NOT_FOUND" in result.output


def test_ask_on_empty_store_says_not_found(runner: CliRunner) -> None:
    result = runner.invoke(app, ["ask", "anything"])
    assert result.exit_code == 0, result.output
    assert "No documents indexed" in result.output
    assert "status: NOT_FOUND" in result.output


def test_ask_unknown_doc_exits_1(runner: CliRunner) -> None:
    result = runner.invoke(app, ["ask", "anything", "--doc", "c" * 64])
    assert result.exit_code == 1
    assert "Document not found" in result.output


def test_ask_with_ollama_down_exits_1_with_health_message(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_ADAPTERS", "real")
    monkeypatch.setenv("RAG_OLLAMA_HOST", "http://127.0.0.1:9")
    result = runner.invoke(app, ["ask", "anything"])
    assert result.exit_code == 1
    assert "Ollama is not running" in result.output
