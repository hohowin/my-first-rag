from pathlib import Path

import pytest
from typer.testing import CliRunner


@pytest.fixture(autouse=True)
def fake_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RAG_ADAPTERS", "fake")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / "chroma"))


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()
