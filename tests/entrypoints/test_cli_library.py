from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag.core.models import SHORT_ID_LEN
from rag.entrypoints.cli import app
from tests.helpers import FIXTURES, make_pdf

pytestmark = pytest.mark.integration


def ingest(runner: CliRunner, path: Path) -> str:
    result = runner.invoke(app, ["ingest", str(path)])
    assert result.exit_code == 0, result.output
    return result.output.split("doc_id=")[1][:SHORT_ID_LEN]


def test_list_empty(runner: CliRunner) -> None:
    result = runner.invoke(app, ["list"])
    assert result.exit_code == 0
    assert "No documents indexed" in result.output


def test_list_shows_short_id_filename_pages_chunks(runner: CliRunner) -> None:
    short = ingest(runner, FIXTURES / "text.pdf")
    result = runner.invoke(app, ["list"])
    assert result.exit_code == 0, result.output
    row = next(line for line in result.output.splitlines() if short in line)
    assert "text.pdf" in row
    assert " 3 " in row  # pages


def test_delete_by_short_id_then_list_and_ask_no_longer_see_it(
    runner: CliRunner, tmp_path: Path
) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(make_pdf(["benchmarks are ImageNet and COCO"]))
    short = ingest(runner, pdf)

    result = runner.invoke(app, ["delete", short])
    assert result.exit_code == 0, result.output
    assert "Deleted paper.pdf" in result.output
    assert short not in runner.invoke(app, ["list"]).output
    ask = runner.invoke(app, ["ask", "are the benchmarks ImageNet and COCO"])
    assert "status: NOT_FOUND" in ask.output


def test_delete_unknown_exits_1(runner: CliRunner) -> None:
    result = runner.invoke(app, ["delete", "c" * 12])
    assert result.exit_code == 1
    assert "Document not found" in result.output


def test_ask_accepts_short_doc_id(runner: CliRunner, tmp_path: Path) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(make_pdf(["benchmarks are ImageNet and COCO"]))
    short = ingest(runner, pdf)
    result = runner.invoke(app, ["ask", "are the benchmarks ImageNet and COCO", "--doc", short])
    assert result.exit_code == 0, result.output
    assert "status: ANSWERED" in result.output


@pytest.mark.parametrize("fixture", ["scanned.pdf", "encrypted.pdf"])
def test_rejected_pdf_leaves_no_document(runner: CliRunner, fixture: str) -> None:
    assert runner.invoke(app, ["ingest", str(FIXTURES / fixture)]).exit_code == 1
    assert "No documents indexed" in runner.invoke(app, ["list"]).output
