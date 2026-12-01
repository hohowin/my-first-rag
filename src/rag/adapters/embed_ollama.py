"""EmbedderPort with Ollama. nomic-embed-text expects task prefixes (docs/spike-notes.md).

Callers batch (IngestService drives progress per batch); this adapter embeds what it gets.
`on_cpu` keeps the model off the GPU: on 4 GB, bge-m3 and the LLM evict each other on every
question otherwise (Task 27 spike).
"""

from collections.abc import Sequence
from typing import Any

import ollama

from rag.adapters.ollama_errors import ollama_errors
from rag.core.ports import Vector


class OllamaEmbedder:
    def __init__(self, host: str, model: str, timeout: float = 120.0, on_cpu: bool = False) -> None:
        self._client = ollama.Client(host=host, timeout=timeout)
        self.model_id = model
        self._options: dict[str, Any] | None = {"num_gpu": 0} if on_cpu else None
        nomic = model.startswith("nomic-embed-text")
        self._doc_prefix = "search_document: " if nomic else ""
        self._query_prefix = "search_query: " if nomic else ""

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return self._embed([self._doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> Vector:
        return self._embed([self._query_prefix + text])[0]

    def _embed(self, inputs: list[str]) -> list[Vector]:
        with ollama_errors(self.model_id):
            resp = self._client.embed(model=self.model_id, input=inputs, options=self._options)
        return [list(v) for v in resp.embeddings]
