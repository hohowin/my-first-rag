import time

import pytest

from rag.adapters.ollama_server import OllamaModelServer
from rag.core.models import OllamaUnavailableError
from tests.helpers import refuse_connections


def test_unreachable_server_gives_not_running_message(monkeypatch: pytest.MonkeyPatch) -> None:
    server = OllamaModelServer(host="http://127.0.0.1:9")
    refuse_connections(server._client, "list", monkeypatch)
    with pytest.raises(OllamaUnavailableError, match="Ollama is not running"):
        server.available_models()


@pytest.mark.integration
def test_real_refused_connection_fails_within_the_timeout() -> None:
    start = time.monotonic()
    with pytest.raises(OllamaUnavailableError, match="Ollama is not running"):
        OllamaModelServer(host="http://127.0.0.1:9").available_models()
    assert time.monotonic() - start < 5  # 2 s timeout; Windows refusals take ~2.5 s


@pytest.mark.ollama
def test_lists_pulled_models_from_real_ollama() -> None:
    names = OllamaModelServer(host="http://127.0.0.1:11434").available_models()
    assert "bge-m3:latest" in names


def test_404_from_tags_means_wrong_host_not_missing_model(monkeypatch: pytest.MonkeyPatch) -> None:
    import ollama

    server = OllamaModelServer(host="http://127.0.0.1:9")

    def boom() -> None:
        raise ollama.ResponseError("not found", 404)

    monkeypatch.setattr(server._client, "list", boom)
    with pytest.raises(OllamaUnavailableError, match="404"):
        server.available_models()
