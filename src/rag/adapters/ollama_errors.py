"""Translate ollama-client failures into typed domain errors (shared by Ollama adapters)."""

from collections.abc import Iterator
from contextlib import contextmanager

import httpx
import ollama

from rag.core.models import ModelMissingError, OllamaUnavailableError

# Every way the ollama client reports "could not talk to the server".
TRANSPORT_ERRORS = (ConnectionError, httpx.HTTPError)


@contextmanager
def ollama_errors(model: str) -> Iterator[None]:
    try:
        yield
    except ollama.ResponseError as exc:
        if exc.status_code == 404:
            raise ModelMissingError.for_model(model) from exc
        raise OllamaUnavailableError(f"Ollama error: {exc.error}") from exc
    except TRANSPORT_ERRORS as exc:
        raise OllamaUnavailableError.not_running() from exc
