"""E2E harness: Streamlit in a subprocess with fake adapters and a throwaway store."""

import os
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "src" / "rag" / "entrypoints" / "streamlit_app.py"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


def _wait_healthy(url: str, proc: subprocess.Popen[bytes], log: Path, timeout: float = 60) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"{url}/_stcore/health", timeout=1) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(0.3)
    state = f"exited with code {proc.returncode}" if proc.poll() is not None else "timed out"
    stderr = log.read_text(errors="replace")
    raise RuntimeError(f"Streamlit at {url} {state}\n--- streamlit stderr ---\n{stderr}")


@contextmanager
def streamlit_server(store: Path, **env_overrides: str) -> Iterator[str]:
    """Run the app on a free port with fake adapters and its own store; yield its URL."""
    port = _free_port()
    log = store.parent / f"streamlit-{port}.log"
    env = {**os.environ, "RAG_ADAPTERS": "fake", "RAG_CHROMA_PATH": str(store), **env_overrides}
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(APP),
        "--server.headless=true", "--server.address=127.0.0.1", f"--server.port={port}",
    ]  # fmt: skip
    with log.open("wb") as err:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=err)
        url = f"http://127.0.0.1:{port}"
        try:
            _wait_healthy(url, proc, log)
            yield url
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()  # never leak a server on Windows
                proc.wait(timeout=10)


@pytest.fixture(scope="session")
def app_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """One server for the whole E2E run; tests tolerate documents from earlier tests."""
    with streamlit_server(tmp_path_factory.mktemp("e2e") / "chroma") as url:
        yield url
