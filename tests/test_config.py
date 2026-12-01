import os
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from tests.helpers import isolated_settings

make = isolated_settings


def test_defaults_match_prd_and_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("RAG_"):
            monkeypatch.delenv(key)
    s = make()
    assert s.ollama_host == "http://127.0.0.1:11434"
    assert s.llm_model == "qwen3:4b-instruct"
    assert s.embed_model == "bge-m3"
    assert s.num_ctx == 8192
    assert s.temperature == 0.1
    assert (s.chunk_size, s.overlap, s.min_fragment) == (400, 60, 50)
    assert s.top_k == 4
    assert (s.retrieval, s.hybrid_candidates) == ("hybrid", 20)
    assert s.embed_on_cpu is True
    assert s.score_threshold == 0.40
    assert (s.max_file_mb, s.max_pages) == (50, 500)
    assert s.chroma_path == Path("data/chroma")
    assert s.adapters == "real"
    assert s.debug is False
    assert (s.ocr, s.ocr_lang, s.tessdata) == (False, "eng", Path("data/tessdata"))


def test_env_prefix_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_TOP_K", "6")
    monkeypatch.setenv("RAG_ADAPTERS", "fake")
    s = make()
    assert s.top_k == 6
    assert s.adapters == "fake"


@pytest.mark.parametrize(
    "overrides",
    [
        {"overlap": 400},  # overlap must be < chunk_size
        {"num_ctx": 16384},  # capped for 4 GB VRAM
        {"score_threshold": 1.5},
        {"top_k": 0},
        {"adapters": "mock"},
        {"collection": "ab"},  # Chroma needs 3+ characters
        {"chunk_size": 0},
        {"retrieval": "bm25"},
        {"ocr_lang": "../eng"},  # names a file under tessdata: no paths
        {"ocr_lang": "eng+"},
        {"hybrid_candidates": 0},
        {"retrieval": "hybrid", "top_k": 10, "hybrid_candidates": 5},  # fewer than top_k
    ],
)
def test_invalid_values_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        make(**overrides)


@pytest.mark.parametrize(
    ("model", "threshold"),
    [("bge-m3", 0.40), ("nomic-embed-text", 0.55), ("nomic-embed-text:latest", 0.55)],
)
def test_gate_threshold_defaults_to_the_embedders_calibration(model: str, threshold: float) -> None:
    # Cosine scales differ by embedder (D-08): bge-m3's gate would pass nomic's weak matches.
    assert make(embed_model=model).score_threshold == threshold


def test_gate_threshold_from_env_follows_the_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_EMBED_MODEL", "nomic-embed-text")
    assert make().score_threshold == 0.55


def test_explicit_gate_threshold_wins_over_the_embedder_default() -> None:
    assert make(embed_model="nomic-embed-text", score_threshold=0.3).score_threshold == 0.3
    assert make(embed_model="some-other-embedder").score_threshold == 0.40  # field default


def test_ocr_switch_reads_on_and_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_OCR", "on")
    monkeypatch.setenv("RAG_OCR_LANG", "chi_sim+eng")
    s = make()
    assert (s.ocr, s.ocr_langs) == (True, ["chi_sim", "eng"])
    monkeypatch.setenv("RAG_OCR", "off")
    assert make().ocr is False
