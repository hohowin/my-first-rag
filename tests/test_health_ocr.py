"""OCR readiness is part of the ingest health check (Task 31)."""

from pathlib import Path

import pytest

from rag.bootstrap import health
from rag.core.models import OcrUnavailableError
from tests.helpers import isolated_settings


def test_ocr_on_with_a_missing_language_file_fails_ingest_health(tmp_path: Path) -> None:
    (tmp_path / "eng.traineddata").write_bytes(b"x")
    s = isolated_settings(adapters="fake", ocr=True, ocr_lang="chi_sim+eng", tessdata=tmp_path)
    with pytest.raises(OcrUnavailableError, match=r"chi_sim\.traineddata.*tessdata_fast"):
        health(s, "ingest")  # fake mode still parses real PDFs, so OCR is still checked
    with pytest.raises(OcrUnavailableError):
        health(s, "eval")  # eval ingests the golden docs


def test_ocr_on_with_every_language_file_passes(tmp_path: Path) -> None:
    for lang in ("chi_sim", "eng"):
        (tmp_path / f"{lang}.traineddata").write_bytes(b"x")
    health(
        isolated_settings(adapters="fake", ocr=True, ocr_lang="chi_sim+eng", tessdata=tmp_path),
        "ingest",
    )


def test_ocr_is_not_checked_when_off_or_for_ask(tmp_path: Path) -> None:
    health(isolated_settings(adapters="fake", ocr=False, tessdata=tmp_path), "ingest")
    health(isolated_settings(adapters="fake", ocr=True, tessdata=tmp_path), "ask")
