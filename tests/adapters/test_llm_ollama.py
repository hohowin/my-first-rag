import pytest

from rag.adapters.llm_ollama import OllamaLLM
from rag.core.models import ModelMissingError, OllamaUnavailableError
from tests.helpers import refuse_connections

HOST = "http://127.0.0.1:11434"


@pytest.mark.ollama
def test_streams_multiple_tokens_from_real_model() -> None:
    llm = OllamaLLM(host=HOST, model="qwen3:4b-instruct", num_ctx=2048, temperature=0.1)
    tokens = list(llm.stream("Reply in one short sentence.", "Say hello."))
    assert len(tokens) > 1
    assert "".join(tokens).strip()


@pytest.mark.ollama
def test_missing_model_raises_model_missing() -> None:
    llm = OllamaLLM(host=HOST, model="no-such-model-xyz", num_ctx=2048, temperature=0.1)
    with pytest.raises(ModelMissingError):
        list(llm.stream("s", "p"))


def test_unreachable_host_raises_ollama_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = OllamaLLM(host="http://127.0.0.1:9", model="m", num_ctx=2048, temperature=0.1)
    refuse_connections(llm._client, "chat", monkeypatch)
    with pytest.raises(OllamaUnavailableError):
        list(llm.stream("s", "p"))
