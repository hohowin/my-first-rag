"""`rag eval` input mistakes: one 'Error: ...' line, never a traceback. No store or Ollama."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag.entrypoints.cli import app, eval_collection
from tests.helpers import isolated_settings


def run(runner: CliRunner, tmp_path: Path, *args: str) -> tuple[int, str]:
    result = runner.invoke(
        app, ["eval", "--out", str(tmp_path / "out"), "--store", str(tmp_path / "s"), *args]
    )
    assert not isinstance(result.exception, (ValueError, OSError)), result.exception
    return result.exit_code, result.output


def test_set_without_equals_is_a_usage_error(runner: CliRunner, tmp_path: Path) -> None:
    code, output = run(runner, tmp_path, "--set", "score_threshold")
    assert code == 2
    assert "key=value" in output


def test_missing_golden_file_is_a_usage_error(runner: CliRunner, tmp_path: Path) -> None:
    code, output = run(runner, tmp_path, "--golden", str(tmp_path / "typo.yaml"))
    assert code == 2
    assert "typo.yaml" in output


@pytest.mark.parametrize(
    "text",
    [
        "docs: [a.pdf\n",  # broken YAML
        "items:\n  - {doc: a.pdf, expected_pages: [1]}\n",  # item without a question
    ],
)
def test_bad_golden_file_is_reported(runner: CliRunner, tmp_path: Path, text: str) -> None:
    golden = tmp_path / "golden.yaml"
    golden.write_text(text, encoding="utf-8")
    code, output = run(runner, tmp_path, "--golden", str(golden))
    assert code == 1
    assert "Error:" in output


def test_missing_golden_doc_is_reported(runner: CliRunner, tmp_path: Path) -> None:
    golden = tmp_path / "golden.yaml"
    golden.write_text("docs: [samples/missing.pdf]\nitems: []\n", encoding="utf-8")
    code, output = run(runner, tmp_path, "--golden", str(golden))
    assert code == 1
    assert "missing.pdf" in output


def test_eval_collection_differs_by_embedder() -> None:
    real = isolated_settings(adapters="real")
    fake = isolated_settings(adapters="fake")
    assert eval_collection(real) != eval_collection(fake)
    assert eval_collection(real) == eval_collection(real.model_copy(update={"top_k": 9}))


def test_eval_collection_differs_by_ocr_settings() -> None:
    # OCR changes the stored text, so an OCR run must not reuse OCR-off documents.
    base = isolated_settings(adapters="fake")
    assert eval_collection(base) != eval_collection(isolated_settings(adapters="fake", ocr=True))
    on = isolated_settings(adapters="fake", ocr=True)
    assert eval_collection(on) != eval_collection(on.model_copy(update={"ocr_lang": "chi_sim"}))


def test_eval_with_ocr_on_checks_the_language_files_first(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_ADAPTERS", "fake")
    code, output = run(
        runner, tmp_path, "--set", "ocr=on", "--set", f"tessdata={tmp_path / 'none'}"
    )
    assert code == 1
    assert "eng.traineddata" in output
