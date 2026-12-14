from collections.abc import Iterator
from contextlib import AbstractContextManager
from types import TracebackType
from typing import Any, Self

import pytest

from themis.backend import (
    BackendCapabilities,
    BackendIdentity,
    GenerationRequest,
    GenerationResponse,
    GenerationStreamChunk,
)
from themis.config import BenchmarkCase, BenchmarkSpec
from themis.ollama import OllamaBackend
from themis.runner import execute_benchmark, run_model, validate_backend_capabilities


class Response:
    def __init__(self, document: dict[str, Any]) -> None:
        self.document = document

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self.document


class Client:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def get(self, url: str, *, timeout: float) -> Response:
        self.requests.append({"method": "GET", "url": url, "timeout": timeout})
        return Response({"version": "1.2.3"})

    def post(self, url: str, *, json: dict[str, Any], timeout: float) -> Response:
        self.requests.append({"method": "POST", "url": url, "json": json})
        return Response(
            {
                "response": "yes",
                "total_duration": 20,
                "load_duration": 1,
                "prompt_eval_count": 3,
                "prompt_eval_duration": 10,
                "eval_count": 2,
                "eval_duration": 5,
            }
        )


class StreamResponse(AbstractContextManager["StreamResponse"]):
    def __init__(self, lines: list[str]) -> None:
        self.lines = lines

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def iter_lines(self) -> Iterator[str]:
        yield from self.lines


class StreamClient(Client):
    def stream(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any],
        timeout: float,
    ) -> StreamResponse:
        self.requests.append(
            {"method": method, "url": url, "json": json, "timeout": timeout}
        )
        return StreamResponse(
            [
                '{"response":"po","done":false}',
                (
                    '{"response":"sitive","done":true,"total_duration":20,'
                    '"load_duration":1,"prompt_eval_count":3,'
                    '"prompt_eval_duration":10,"eval_count":2,"eval_duration":5}'
                ),
            ]
        )


def benchmark(*, mode: str = "cold", response_mode: str = "buffered") -> BenchmarkSpec:
    return BenchmarkSpec.model_validate(
        {
            "name": "backend-test",
            "models": ["model-a", "model-b"],
            "prompt_template": "Classify: {input}",
            "generation": {
                "temperature": 0,
                "max_output_tokens": 8,
                "context_length": 1024,
            },
            "execution": {
                "warmup_runs": 0 if mode == "cold" else 1,
                "repetitions": 1,
                "mode": mode,
            },
            "response_mode": response_mode,
            "dataset": "/tmp/cases.jsonl",
            "scorer": "classification",
            "ollama_base_url": "http://ollama.test:1234/",
            "request_timeout_seconds": 7,
        }
    )


def request(*, streaming: bool = False) -> GenerationRequest:
    return GenerationRequest(
        model_name="model-a",
        prompt="Classify: good",
        streaming=streaming,
        model_retention="resident",
        temperature=0,
        max_output_tokens=8,
        context_length=1024,
    )


def test_ollama_backend_maps_health_payload_and_response() -> None:
    client = Client()
    backend = OllamaBackend(benchmark(), client)

    identity = backend.health_check()
    response = backend.generate(request())

    assert identity == BackendIdentity(name="ollama", version="1.2.3")
    assert backend.identity == identity
    assert client.requests[0] == {
        "method": "GET",
        "url": "http://ollama.test:1234/api/version",
        "timeout": 7,
    }
    assert client.requests[1]["json"] == {
        "model": "model-a",
        "prompt": "Classify: good",
        "stream": False,
        "keep_alive": -1,
        "options": {"temperature": 0.0, "num_predict": 8, "num_ctx": 1024},
    }
    assert response.text == "yes"
    assert response.backend_duration_ns == 20
    assert response.prompt_token_count == 3
    assert response.raw_response["eval_duration"] == 5


def test_ollama_backend_parses_ndjson_into_normalized_stream_chunks() -> None:
    client = StreamClient()
    backend = OllamaBackend(benchmark(response_mode="streaming"), client)

    chunks = list(backend.generate_stream(request(streaming=True)))

    assert [chunk.text for chunk in chunks] == ["po", "sitive"]
    assert chunks[-1].done is True
    assert chunks[-1].final_response is not None
    assert chunks[-1].final_response.text == "positive"
    assert chunks[-1].final_response.raw_response["stream_chunks"][0] == {
        "response": "po",
        "done": False,
    }


class BackendDouble:
    def __init__(self, capabilities: BackendCapabilities | None = None) -> None:
        self._capabilities = capabilities or BackendCapabilities(
            buffered_generation=True,
            streaming_generation=True,
            warm_up=True,
            unload=True,
            cold_requests=True,
            resident_requests=True,
        )
        self.events: list[tuple[str, str]] = []

    @property
    def identity(self) -> BackendIdentity:
        return BackendIdentity(name="test")

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._capabilities

    def health_check(self) -> BackendIdentity:
        return self.identity

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.events.append(("generate", request.model_name))
        return GenerationResponse(text="yes", raw_response={"response": "yes"})

    def generate_stream(
        self, request: GenerationRequest
    ) -> Iterator[GenerationStreamChunk]:
        yield GenerationStreamChunk(
            text="yes",
            done=True,
            final_response=GenerationResponse(
                text="yes", raw_response={"response": "yes"}
            ),
            raw_chunk={"text": "yes", "done": True},
        )

    def warm_up(self, request: GenerationRequest) -> None:
        self.events.append(("warm_up", request.model_name))

    def unload(self, model_name: str) -> None:
        self.events.append(("unload", model_name))


def test_runner_uses_backend_interface_and_allows_unavailable_metrics() -> None:
    backend = BackendDouble()
    measurement = run_model(
        backend,
        benchmark(),
        BenchmarkCase(id="one", input="good", expected="yes"),
        "model-a",
        1,
    )

    assert measurement.is_correct is True
    assert measurement.ollama_duration_ns is None
    assert measurement.load_duration_ns is None
    assert measurement.prompt_token_count is None
    assert measurement.output_tokens_per_second is None
    assert backend.events == [("generate", "model-a")]


@pytest.mark.parametrize(
    ("mode", "response_mode", "capability", "message"),
    [
        ("cold", "streaming", "streaming_generation", "streaming generation"),
        ("cold", "buffered", "cold_requests", "cold lifecycle"),
        ("warm", "buffered", "warm_up", "warm lifecycle"),
        ("warm", "buffered", "resident_requests", "warm lifecycle"),
        ("cold", "buffered", "unload", "unloading"),
    ],
)
def test_backend_capability_validation(
    mode: str,
    response_mode: str,
    capability: str,
    message: str,
) -> None:
    values = {
        "buffered_generation": True,
        "streaming_generation": True,
        "warm_up": True,
        "unload": True,
        "cold_requests": True,
        "resident_requests": True,
    }
    values[capability] = False
    backend = BackendDouble(BackendCapabilities.model_validate(values))

    with pytest.raises(ValueError, match=message):
        validate_backend_capabilities(
            backend, benchmark(mode=mode, response_mode=response_mode)
        )


def test_backend_lifecycle_is_used_by_execution_core() -> None:
    backend = BackendDouble()
    execute_benchmark(
        backend,
        benchmark(mode="warm"),
        [BenchmarkCase(id="one", input="good", expected="yes")],
    )

    assert backend.events == [
        ("unload", "model-a"),
        ("warm_up", "model-a"),
        ("generate", "model-a"),
        ("unload", "model-a"),
        ("unload", "model-b"),
        ("warm_up", "model-b"),
        ("generate", "model-b"),
        ("unload", "model-b"),
    ]
