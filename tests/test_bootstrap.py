from pathlib import Path

import pytest

from rag.bootstrap import build
from rag.config import Settings
from rag.core.models import StoreError
from tests.helpers import isolated_settings

pytestmark = pytest.mark.integration


def settings(tmp_path: Path, adapters: str) -> Settings:
    return isolated_settings(chroma_path=tmp_path / "chroma", adapters=adapters)


@pytest.mark.parametrize("retrieval", ["vector", "hybrid"])
def test_retrieval_setting_selects_the_ask_path(tmp_path: Path, retrieval: str) -> None:
    s = isolated_settings(chroma_path=tmp_path / "chroma", adapters="fake", retrieval=retrieval)
    assert build(s).ask.retrieval == retrieval


def test_fake_and_real_embedders_cannot_share_a_collection(tmp_path: Path) -> None:
    build(settings(tmp_path, "fake"))
    with pytest.raises(StoreError, match="hash-768"):
        build(settings(tmp_path, "real"))
