"""Health check (US-010): Ollama is reachable and every configured model is pulled."""

from collections.abc import Iterable

from rag.core.models import ModelMissingError, with_tag
from rag.core.ports import ModelServerPort


def check_health(server: ModelServerPort, required: Iterable[str]) -> None:
    """Raises OllamaUnavailableError or ModelMissingError with a user-facing fix."""
    available = {with_tag(n) for n in server.available_models()}
    for name in required:
        if with_tag(name) not in available:
            raise ModelMissingError.for_model(name)
