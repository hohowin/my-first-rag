"""ModelServerPort with Ollama: GET /api/tags with a short timeout (US-010)."""

import ollama

from rag.adapters.ollama_errors import TRANSPORT_ERRORS
from rag.core.models import OllamaUnavailableError


class OllamaModelServer:
    def __init__(self, host: str, timeout: float = 2.0) -> None:
        self._host = host
        self._client = ollama.Client(host=host, timeout=timeout)

    def available_models(self) -> set[str]:
        try:
            resp = self._client.list()
        except ollama.ResponseError as exc:  # here 404 means wrong host, not a missing model
            raise OllamaUnavailableError(
                f"{self._host} answered HTTP {exc.status_code}; is RAG_OLLAMA_HOST right?"
            ) from exc
        except TRANSPORT_ERRORS as exc:
            raise OllamaUnavailableError.not_running() from exc
        return {m.model for m in resp.models if m.model}
