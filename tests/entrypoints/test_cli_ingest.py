import hashlib
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag.entrypoints.cli import app
from tests.helpers import FIXTURES, make_pdf

pytestmark = pytest.mark.integration


def write_pdf(path: Path, pages: int) -> bytes:
    data = make_pdf([f"Page {i + 1} talks about topic {i}. " * 5 for i in range(pages)])
    path.write_bytes(data)
    return data


def test_ingest_prints_summary(runner: CliRunner, tmp_path: Path) -> None:
    pdf = tmp_path / "paper.pdf"
    data = write_pdf(pdf, pages=3)
    result = runner.invoke(app, ["ingest", str(pdf)])
    assert result.exit_code == 0, result.output
    pattern = r"Indexed paper\.pdf: 3 pages, (\d+) chunks \(doc_id=([0-9a-f]{12})\)"
    m = re.search(pattern, result.output)
    assert m, result.output
    assert int(m.group(1)) >= 3
    assert m.group(2) == hashlib.sha256(data).hexdigest()[:12]


def test_ingest_twice_reports_already_indexed(runner: CliRunner, tmp_path: Path) -> None:
    pdf = tmp_path / "paper.pdf"
    write_pdf(pdf, pages=2)
    assert runner.invoke(app, ["ingest", str(pdf)]).exit_code == 0
    copy = tmp_path / "renamed copy.pdf"
    copy.write_bytes(pdf.read_bytes())
    result = runner.invoke(app, ["ingest", str(copy)])
    assert result.exit_code == 0
    assert "renamed copy.pdf is already indexed" in result.output


def test_ingest_unreadable_file_exits_1_with_message(runner: CliRunner, tmp_path: Path) -> None:
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"garbage")
    result = runner.invoke(app, ["ingest", str(bad)])
    assert result.exit_code == 1
    assert "not a readable PDF" in result.output


def test_ingest_missing_file_is_a_usage_error(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(app, ["ingest", str(tmp_path / "nope.pdf")])
    assert result.exit_code == 2


def test_bad_setting_is_a_one_line_error(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_OVERLAP", "500")
    pdf = tmp_path / "paper.pdf"
    write_pdf(pdf, pages=1)
    result = runner.invoke(app, ["ingest", str(pdf)])
    assert result.exit_code == 1
    assert "overlap" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    ("fixture", "message"),
    [
        ("scanned.pdf", "This PDF appears to be scanned. Set RAG_OCR=on to read it with OCR."),
        ("encrypted.pdf", "The PDF is password-protected."),
    ],
)
def test_bad_pdf_fixtures_print_exact_message_and_exit_1(
    runner: CliRunner, fixture: str, message: str
) -> None:
    result = runner.invoke(app, ["ingest", str(FIXTURES / fixture)])
    assert result.exit_code == 1
    assert f"Error: {message}" in " ".join(result.output.split())


def test_page_limit_from_env(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_MAX_PAGES", "5")
    pdf = tmp_path / "long.pdf"
    write_pdf(pdf, pages=14)
    result = runner.invoke(app, ["ingest", str(pdf)])
    assert result.exit_code == 1
    assert "The PDF has 14 pages; the limit is 5 pages (RAG_MAX_PAGES)." in " ".join(
        result.output.split()
    )


def test_text_fixture_ingests(runner: CliRunner) -> None:
    result = runner.invoke(app, ["ingest", str(FIXTURES / "text.pdf")])
    assert result.exit_code == 0, result.output
    assert "Indexed text.pdf: 3 pages" in result.output
