import pytest

from rag.core.models import ModelMissingError, OllamaUnavailableError
from rag.services.health import check_health

REQUIRED = ["qwen3:4b-instruct", "nomic-embed-text"]


class StubServer:
    def __init__(self, models: set[str]) -> None:
        self.models = models

    def available_models(self) -> set[str]:
        return self.models


class DownServer:
    def available_models(self) -> set[str]:
        raise OllamaUnavailableError.not_running()


def test_healthy_when_both_models_are_pulled() -> None:
    check_health(StubServer({"qwen3:4b-instruct", "nomic-embed-text:latest"}), REQUIRED)


def test_untagged_name_matches_latest_and_vice_versa() -> None:
    check_health(StubServer({"qwen3:4b-instruct", "nomic-embed-text"}), ["nomic-embed-text:latest"])
    check_health(StubServer({"nomic-embed-text:latest"}), ["nomic-embed-text"])


def test_ollama_down_gives_exact_message() -> None:
    with pytest.raises(OllamaUnavailableError) as exc:
        check_health(DownServer(), REQUIRED)
    assert str(exc.value) == "Ollama is not running — start it with `ollama serve`."


def test_missing_model_gives_exact_message() -> None:
    with pytest.raises(ModelMissingError) as exc:
        check_health(StubServer({"nomic-embed-text:latest"}), REQUIRED)
    assert str(exc.value) == (
        "Model `qwen3:4b-instruct` not found — run `ollama pull qwen3:4b-instruct`."
    )


def test_a_different_tag_does_not_count() -> None:
    with pytest.raises(ModelMissingError):
        check_health(StubServer({"qwen3:8b", "nomic-embed-text"}), REQUIRED)


def test_registry_host_with_port_is_not_mistaken_for_a_tag() -> None:
    check_health(StubServer({"myhost:5000/llama3:latest"}), ["myhost:5000/llama3"])
