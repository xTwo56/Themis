import json
import os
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
from themis.config import BenchmarkSpec, OpenAICompatibleBackendConfig


class HttpResponse(Protocol):
    def raise_for_status(self) -> None: ...

    def json(self) -> Any: ...

    def iter_lines(self) -> Any: ...


class HttpClient(Protocol):
    def get(
        self, url: str, *, headers: dict[str, str], timeout: float
    ) -> HttpResponse: ...

    def post(
        self,
        url: str,
        *,
        json: dict[str, Any],
        headers: dict[str, str],
        timeout: float,
    ) -> HttpResponse: ...

    def stream(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any],
        headers: dict[str, str],
        timeout: float,
    ) -> Any: ...


class OpenAICompatibleBackend:
    def __init__(self, benchmark: BenchmarkSpec, client: HttpClient) -> None:
        config = benchmark.backend
        if not isinstance(config, OpenAICompatibleBackendConfig):
            raise TypeError("OpenAI-compatible backend configuration is required")
        self._client = client
        self._base_url = str(config.base_url).rstrip("/")
        self._timeout = benchmark.request_timeout_seconds
        self._models = benchmark.models
        self._headers = {"Accept": "application/json"}
        if config.api_key_env is not None:
            api_key = os.environ.get(config.api_key_env)
            if not api_key:
                raise ValueError(
                    f"API key environment variable {config.api_key_env!r} is not set"
                )
            self._headers["Authorization"] = f"Bearer {api_key}"

    @property
    def identity(self) -> BackendIdentity:
        return BackendIdentity(name="openai_compatible")

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            buffered_generation=True,
            streaming_generation=True,
            warm_up=True,
            unload=False,
            cold_requests=False,
            resident_requests=True,
        )

    @property
    def models_url(self) -> str:
        return f"{self._base_url}/v1/models"

    @property
    def completions_url(self) -> str:
        return f"{self._base_url}/v1/completions"

    def health_check(self) -> BackendIdentity:
        try:
            response = self._client.get(
                self.models_url,
                headers=self._headers,
                timeout=self._timeout,
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise RuntimeError(
                f"OpenAI-compatible backend is unavailable at {self._base_url}: {error}"
            ) from error
        document = response.json()
        available_models = _model_ids(document)
        missing_models = [
            model for model in self._models if model not in available_models
        ]
        if missing_models:
            raise RuntimeError(
                "OpenAI-compatible backend is missing configured models: "
                + ", ".join(missing_models)
            )
        return self.identity

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        response = self._client.post(
            self.completions_url,
            json=self._request_body(request, streaming=False),
            headers=self._headers,
            timeout=self._timeout,
        )
        response.raise_for_status()
        document = response.json()
        if not isinstance(document, dict):
            raise TypeError("OpenAI-compatible response must be a JSON object")
        return _map_response(document)

    def generate_stream(
        self, request: GenerationRequest
    ) -> Iterator[GenerationStreamChunk]:
        chunks: list[dict[str, Any]] = []
        response_parts: list[str] = []
        usage: dict[str, Any] | None = None
        done_received = False
        with self._client.stream(
            "POST",
            self.completions_url,
            json=self._request_body(request, streaming=True),
            headers=self._headers,
            timeout=self._timeout,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    raise ValueError(
                        "OpenAI-compatible stream contained invalid SSE data"
                    )
                payload = line.removeprefix("data:").strip()
                if payload == "[DONE]":
                    done_received = True
                    raw_response: dict[str, Any] = {
                        "response": "".join(response_parts),
                        "stream_chunks": chunks,
                    }
                    if usage is not None:
                        raw_response["usage"] = usage
                    yield GenerationStreamChunk(
                        done=True,
                        final_response=_map_response(raw_response),
                        raw_chunk={"data": "[DONE]"},
                    )
                    break
                chunk = json.loads(payload)
                if not isinstance(chunk, dict):
                    raise TypeError(
                        "OpenAI-compatible stream chunk must be a JSON object"
                    )
                if "error" in chunk:
                    raise RuntimeError(
                        f"OpenAI-compatible streaming error: {chunk['error']}"
                    )
                chunks.append(chunk)
                chunk_usage = chunk.get("usage")
                if isinstance(chunk_usage, dict):
                    usage = chunk_usage
                text = _completion_text(chunk, allow_empty_choices=True)
                if text:
                    response_parts.append(text)
                yield GenerationStreamChunk(text=text, raw_chunk=chunk)
        if not done_received:
            raise ValueError("OpenAI-compatible stream ended without [DONE]")

    def warm_up(self, request: GenerationRequest) -> None:
        if request.streaming:
            for _ in self.generate_stream(request):
                pass
            return
        self.generate(request)

    def unload(self, model_name: str) -> None:
        del model_name
        raise NotImplementedError(
            "OpenAI-compatible APIs do not define model unloading"
        )

    @staticmethod
    def _request_body(request: GenerationRequest, *, streaming: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": request.model_name,
            "prompt": request.prompt,
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
            "stream": streaming,
        }
        if streaming:
            body["stream_options"] = {"include_usage": True}
        return body


def create_openai_client(benchmark: BenchmarkSpec) -> httpx.Client:
    return httpx.Client(timeout=benchmark.request_timeout_seconds)


def _model_ids(document: Any) -> set[str]:
    if not isinstance(document, dict) or not isinstance(document.get("data"), list):
        raise TypeError("OpenAI-compatible models response must contain a data list")
    model_ids: set[str] = set()
    for item in document["data"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise TypeError("OpenAI-compatible model entry must contain a string ID")
        model_ids.add(item["id"])
    return model_ids


def _map_response(document: dict[str, Any]) -> GenerationResponse:
    text = document.get("response")
    if text is None:
        text = _completion_text(document)
    if not isinstance(text, str):
        raise TypeError("OpenAI-compatible completion text must be a string")
    usage = document.get("usage")
    prompt_tokens = None
    completion_tokens = None
    if usage is not None:
        if not isinstance(usage, dict):
            raise TypeError("OpenAI-compatible usage must be a JSON object")
        prompt_tokens = _optional_int(usage, "prompt_tokens")
        completion_tokens = _optional_int(usage, "completion_tokens")
    return GenerationResponse(
        text=text,
        prompt_token_count=prompt_tokens,
        output_token_count=completion_tokens,
        raw_response=document,
    )


def _completion_text(
    document: dict[str, Any], *, allow_empty_choices: bool = False
) -> str:
    choices = document.get("choices")
    if allow_empty_choices and choices == []:
        return ""
    if not isinstance(choices, list) or not choices:
        raise TypeError("OpenAI-compatible completion must contain choices")
    first_choice = choices[0]
    if not isinstance(first_choice, dict) or not isinstance(
        first_choice.get("text"), str
    ):
        raise TypeError("OpenAI-compatible completion choice must contain text")
    return first_choice["text"]


def _optional_int(document: dict[str, Any], field: str) -> int | None:
    value = document.get(field)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"OpenAI-compatible usage field {field!r} must be an integer")
    return value
