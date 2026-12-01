from rag.bootstrap import required_models
from tests.helpers import isolated_settings


def test_ingest_needs_only_the_embed_model() -> None:
    s = isolated_settings(llm_model="not-pulled", embed_model="nomic-embed-text")
    assert required_models(s, "ingest") == ["nomic-embed-text"]
    assert required_models(s, "ask") == ["nomic-embed-text", "not-pulled"]
    assert required_models(s, "eval") == required_models(s, "ask")  # eval ingests, then asks
