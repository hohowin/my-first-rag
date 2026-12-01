"""LLMPort with Ollama chat streaming. Use an Instruct model (see docs/local-llm-setup.md §6)."""

from collections.abc import Iterator

import ollama

from rag.adapters.ollama_errors import ollama_errors


class OllamaLLM:
    def __init__(
        self,
        host: str,
        model: str,
        num_ctx: int,
        temperature: float,
        timeout: float = 300.0,
    ) -> None:
        self._client = ollama.Client(host=host, timeout=timeout)
        self._model = model
        self._options = {"num_ctx": num_ctx, "temperature": temperature}

    def stream(self, system: str, prompt: str) -> Iterator[str]:
        # Errors can surface when the stream opens or mid-way; translate both.
        with ollama_errors(self._model):
            for part in self._client.chat(
                model=self._model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                stream=True,
                options=self._options,
            ):
                if part.message.content:
                    yield part.message.content
