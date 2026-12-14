import json
from collections.abc import Iterator
from typing import Any, Protocol

import httpx

from themis.backend import (
    BackendCapabilities,
    BackendIdentity,
    GenerationRequest,
    GenerationResponse,
    GenerationStreamChunk,
)
from themis.config import BenchmarkSpec


class HttpResponse(Protocol):
    def raise_for_status(self) -> None: ...

    def json(self) -> Any: ...

    def iter_lines(self) -> Any: ...


class HttpClient(Protocol):
    def get(self, url: str, *, timeout: float) -> HttpResponse: ...

    def post(
        self,
        url: str,
        *,
        json: dict[str, Any],
        timeout: float,
    ) -> HttpResponse: ...

    def stream(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any],
        timeout: float,
    ) -> Any: ...


class OllamaBackend:
    def __init__(self, benchmark: BenchmarkSpec, client: HttpClient) -> None:
        self._client = client
        self._base_url = str(benchmark.ollama_base_url).rstrip("/")
        self._timeout = benchmark.request_timeout_seconds
        self._identity = BackendIdentity(name="ollama")

    @property
    def identity(self) -> BackendIdentity:
        return self._identity

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            buffered_generation=True,
            streaming_generation=True,
            warm_up=True,
            unload=True,
            cold_requests=True,
            resident_requests=True,
        )

    @property
    def generate_url(self) -> str:
        return f"{self._base_url}/api/generate"

    @property
    def version_url(self) -> str:
        return f"{self._base_url}/api/version"

    def health_check(self) -> BackendIdentity:
        try:
            response = self._client.get(self.version_url, timeout=self._timeout)
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise RuntimeError(
                f"Ollama is unavailable at {self._base_url}: {error}"
            ) from error
        document = response.json()
        if not isinstance(document, dict) or not isinstance(
            document.get("version"), str
        ):
            raise TypeError("Ollama version response does not contain a string version")
        self._identity = BackendIdentity(name="ollama", version=document["version"])
        return self._identity

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        response = self._client.post(
            self.generate_url,
            json=self._request_body(request, streaming=False),
            timeout=self._timeout,
        )
        response.raise_for_status()
        document = response.json()
        if not isinstance(document, dict):
            raise TypeError("Ollama response must be a JSON object")
        return self._map_response(document)

    def generate_stream(
        self, request: GenerationRequest
    ) -> Iterator[GenerationStreamChunk]:
        chunks: list[dict[str, Any]] = []
        response_parts: list[str] = []
        final_chunk: dict[str, Any] | None = None
        with self._client.stream(
            "POST",
            self.generate_url,
            json=self._request_body(request, streaming=True),
            timeout=self._timeout,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                if not isinstance(chunk, dict):
                    raise TypeError("Ollama stream chunk must be a JSON object")
                chunks.append(chunk)
                if "error" in chunk:
                    raise RuntimeError(f"Ollama streaming error: {chunk['error']}")
                output = chunk.get("response", "")
                if not isinstance(output, str):
                    raise TypeError("Ollama stream response chunk must be a string")
                if output:
                    response_parts.append(output)
                done = chunk.get("done") is True
                if done:
                    final_chunk = chunk
                    raw_response = {
                        **final_chunk,
                        "response": "".join(response_parts),
                        "stream_chunks": chunks,
                    }
                    yield GenerationStreamChunk(
                        text=output,
                        done=True,
                        final_response=self._map_response(raw_response),
                        raw_chunk=chunk,
                    )
                    break
                yield GenerationStreamChunk(text=output, raw_chunk=chunk)
        if final_chunk is None:
            raise ValueError("Ollama stream ended without a final done chunk")

    def warm_up(self, request: GenerationRequest) -> None:
        if request.streaming:
            for _ in self.generate_stream(request):
                pass
            return
        response = self._client.post(
            self.generate_url,
            json=self._request_body(request, streaming=False),
            timeout=self._timeout,
        )
        response.raise_for_status()

    def unload(self, model_name: str) -> None:
        response = self._client.post(
            self.generate_url,
            json={"model": model_name, "keep_alive": 0},
            timeout=self._timeout,
        )
        response.raise_for_status()

    @staticmethod
    def _request_body(request: GenerationRequest, *, streaming: bool) -> dict[str, Any]:
        keep_alive = 0 if request.model_retention == "unload_after" else -1
        return {
            "model": request.model_name,
            "prompt": request.prompt,
            "stream": streaming,
            "keep_alive": keep_alive,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_output_tokens,
                "num_ctx": request.context_length,
            },
        }

    @staticmethod
    def _map_response(document: dict[str, Any]) -> GenerationResponse:
        text = document.get("response")
        if not isinstance(text, str):
            raise TypeError("Ollama response does not contain response text")
        return GenerationResponse(
            text=text,
            backend_duration_ns=_optional_int(document, "total_duration"),
            load_duration_ns=_optional_int(document, "load_duration"),
            prompt_token_count=_optional_int(document, "prompt_eval_count"),
            prompt_duration_ns=_optional_int(document, "prompt_eval_duration"),
            output_token_count=_optional_int(document, "eval_count"),
            output_duration_ns=_optional_int(document, "eval_duration"),
            raw_response=document,
        )


def create_ollama_client(benchmark: BenchmarkSpec) -> httpx.Client:
    return httpx.Client(timeout=benchmark.request_timeout_seconds)


def _optional_int(document: dict[str, Any], field: str) -> int | None:
    value = document.get(field)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"Ollama response field {field!r} must be an integer")
    return value
