import pytest

from rag.adapters.embed_ollama import OllamaEmbedder
from rag.core.models import ModelMissingError, OllamaUnavailableError
from tests.helpers import refuse_connections


@pytest.mark.ollama
def test_embed_documents_and_query_against_real_ollama() -> None:
    emb = OllamaEmbedder(host="http://127.0.0.1:11434", model="nomic-embed-text")
    vecs = emb.embed_documents(["datasets used for evaluation", "capital of Peru", "training time"])
    assert len(vecs) == 3
    assert {len(v) for v in vecs} == {768}
    assert len(emb.embed_query("which datasets?")) == 768


@pytest.mark.ollama
def test_missing_model_raises_model_missing() -> None:
    emb = OllamaEmbedder(host="http://127.0.0.1:11434", model="no-such-model-xyz")
    with pytest.raises(ModelMissingError):
        emb.embed_query("hi")


def test_unreachable_host_raises_ollama_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    emb = OllamaEmbedder(host="http://127.0.0.1:9", model="nomic-embed-text")
    refuse_connections(emb._client, "embed", monkeypatch)
    with pytest.raises(OllamaUnavailableError):
        emb.embed_query("hi")


class Recorder:
    """Stands in for ollama.Client.embed and keeps its keyword arguments."""

    def __init__(self) -> None:
        self.kwargs: list[dict[str, object]] = []

    def __call__(self, **kwargs: object) -> object:
        self.kwargs.append(kwargs)
        inputs = kwargs["input"]
        assert isinstance(inputs, list)
        return type("Resp", (), {"embeddings": [[1.0, 0.0]] * len(inputs)})()


@pytest.mark.parametrize(("on_cpu", "options"), [(False, None), (True, {"num_gpu": 0})])
def test_on_cpu_keeps_the_embedder_off_the_gpu(
    monkeypatch: pytest.MonkeyPatch, on_cpu: bool, options: object
) -> None:
    # bge-m3 on the GPU evicts the LLM on every question (docs/spike-notes.md, Task 27).
    emb = OllamaEmbedder(host="http://127.0.0.1:9", model="bge-m3", on_cpu=on_cpu)
    recorder = Recorder()
    monkeypatch.setattr(emb._client, "embed", recorder)
    emb.embed_documents(["a", "b"])
    emb.embed_query("q")
    assert [k.get("options") for k in recorder.kwargs] == [options, options]
