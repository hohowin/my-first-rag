import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag.entrypoints.cli import app
from tests.helpers import FIXTURES

pytestmark = pytest.mark.integration


def golden(tmp_path: Path) -> Path:
    path = tmp_path / "golden.yaml"
    path.write_text(
        f"""
docs: ["{(FIXTURES / "text.pdf").as_posix()}"]
items:
  - question: "Do we evaluate on ImageNet, CIFAR-100 and COCO?"
    doc: text.pdf
    expected_pages: [2]
  - question: "Capital city Peru?"
    out_of_scope: true
""",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("retrieval", ["vector", "hybrid"])
def test_eval_prints_table_and_writes_results(
    runner: CliRunner, tmp_path: Path, retrieval: str
) -> None:
    out = tmp_path / "results"
    result = runner.invoke(
        app,
        ["eval", "--golden", str(golden(tmp_path)), "--out", str(out),
         "--store", str(tmp_path / "eval-store"), "--set", "score_threshold=0.3",
         "--set", f"retrieval={retrieval}"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "hit@4" in result.output
    assert "citation validity" in result.output
    (written,) = out.glob("*.json")
    data = json.loads(written.read_text(encoding="utf-8"))
    assert data["config"]["score_threshold"] == 0.3
    assert data["config"]["retrieval"] == retrieval
    assert data["config"]["hybrid_candidates"] == 20
    assert "embed_on_cpu" in data["config"]  # CPU and GPU runs must not share a result hash
    assert data["metrics"]["hit_at_k"] == 1.0
    assert data["metrics"]["refusal_correctness"] == 1.0
    assert [r["status"] for r in data["results"]] == ["ANSWERED", "NOT_FOUND"]


def test_eval_rejects_unknown_setting(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(app, ["eval", "--golden", str(golden(tmp_path)), "--set", "nope=1"])
    assert result.exit_code == 2
    assert "unknown setting" in result.output
