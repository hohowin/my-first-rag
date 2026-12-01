from collections.abc import Iterator

import pytest


@pytest.fixture(scope="session", autouse=True)
def _log_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Keep test logs and traces out of the repo's data/logs (Streamlit E2E inherits it)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("RAG_LOG_DIR", str(tmp_path_factory.mktemp("logs")))
        yield
