"""The memory and Chroma VectorStorePort implementations, shared by adapter tests."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from rag.adapters.fakes import HashEmbedder, InMemoryStore
from rag.core.ports import VectorStorePort


@pytest.fixture(
    params=[
        pytest.param("memory"),
        pytest.param("chroma", marks=pytest.mark.integration),
    ]
)
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[VectorStorePort]:
    """Vectors come from HashEmbedder(dim=64)."""
    if request.param == "memory":
        yield InMemoryStore()
    else:
        from rag.adapters.store_chroma import ChromaStore

        embedder_id = HashEmbedder(dim=64).model_id
        yield ChromaStore(path=tmp_path / "chroma", collection="test", embedder_id=embedder_id)
