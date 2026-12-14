import json
from collections.abc import Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import pytest
import yaml

from themis import runner
from themis.config import BenchmarkCase, BenchmarkSpec, load_benchmark
from themis.openai_compatible import OpenAICompatibleBackend
from themis.persistence import load_run_manifest, run_persisted_benchmark
from themis.runner import execute_benchmark, run_model


class Response:
    def __init__(self, document: dict[str, Any]) -> None:
        self.document = document

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self.document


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


class Client:
    def __init__(self, *, stream_lines: list[str] | None = None) -> None:
        self.stream_lines = stream_lines or []
        self.requests: list[dict[str, Any]] = []

    def get(self, url: str, *, headers: dict[str, str], timeout: float) -> Response:
        self.requests.append(
            {"method": "GET", "url": url, "headers": headers, "timeout": timeout}
        )
        return Response({"data": [{"id": "model-a"}, {"id": "model-b"}]})

    def post(
        self,
        url: str,
        *,
        json: dict[str, Any],
        headers: dict[str, str],
        timeout: float,
    ) -> Response:
        self.requests.append(
            {
                "method": "POST",
                "url": url,
                "json": json,
                "headers": headers,
                "timeout": timeout,
            }
        )
        return Response(
            {
                "id": "completion-1",
                "choices": [{"text": "positive"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 1},
            }
        )

    def stream(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any],
        headers: dict[str, str],
        timeout: float,
    ) -> StreamResponse:
        self.requests.append(
            {
                "method": method,
                "url": url,
                "json": json,
                "headers": headers,
                "timeout": timeout,
            }
        )
        return StreamResponse(self.stream_lines)


def benchmark(
    *, response_mode: str = "buffered", api_key_env: str | None = None
) -> BenchmarkSpec:
    backend: dict[str, Any] = {
        "type": "openai_compatible",
        "base_url": "http://local.test:8080/",
    }
    if api_key_env is not None:
        backend["api_key_env"] = api_key_env
    return BenchmarkSpec.model_validate(
        {
            "name": "openai-test",
            "models": ["model-a", "model-b"],
            "prompt_template": "Classify: {input}",
            "generation": {
                "temperature": 0.25,
                "max_output_tokens": 7,
                "context_length": 1024,
            },
            "execution": {"warmup_runs": 1, "repetitions": 1, "mode": "warm"},
            "response_mode": response_mode,
            "backend": backend,
            "dataset": "/tmp/cases.jsonl",
            "scorer": "classification",
            "request_timeout_seconds": 9,
        }
    )


def test_health_and_buffered_completion_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "secret-value")
    spec = benchmark(api_key_env="LOCAL_API_KEY")
    client = Client()
    backend = OpenAICompatibleBackend(spec, client)

    identity = backend.health_check()
    measurement = run_model(
        backend,
        spec,
        BenchmarkCase(id="one", input="great", expected="positive"),
        "model-a",
        1,
    )

    assert identity.name == "openai_compatible"
    assert client.requests[0]["url"] == "http://local.test:8080/v1/models"
    request = client.requests[1]
    assert request["url"] == "http://local.test:8080/v1/completions"
    assert request["json"] == {
        "model": "model-a",
        "prompt": "Classify: great",
        "temperature": 0.25,
        "max_tokens": 7,
        "stream": False,
    }
    assert request["headers"]["Authorization"] == "Bearer secret-value"
    assert measurement.response_text == "positive"
    assert measurement.prompt_token_count == 4
    assert measurement.output_token_count == 1
    assert measurement.ollama_duration_ns is None
    assert measurement.load_duration_ns is None
    assert "secret-value" not in measurement.model_dump_json()
    assert "secret-value" not in spec.model_dump_json()


def test_streaming_sse_reconstructs_text_usage_and_ttft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = [
        "data: " + json.dumps({"choices": [{"text": ""}]}),
        "data: " + json.dumps({"choices": [{"text": "posi"}]}),
        "data: " + json.dumps({"choices": [{"text": "tive"}]}),
        "data: "
        + json.dumps(
            {
                "choices": [],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            }
        ),
        "data: [DONE]",
    ]
    spec = benchmark(response_mode="streaming")
    client = Client(stream_lines=lines)
    times = iter([100, 160, 300])
    monkeypatch.setattr(runner.time, "perf_counter_ns", lambda: next(times))

    measurement = run_model(
        OpenAICompatibleBackend(spec, client),
        spec,
        BenchmarkCase(id="one", input="great", expected="positive"),
        "model-a",
        1,
    )

    assert measurement.response_text == "positive"
    assert measurement.ttft_ns == 60
    assert measurement.client_duration_ns == 200
    assert measurement.prompt_token_count == 4
    assert measurement.output_token_count == 2
    assert client.requests[0]["json"]["stream_options"] == {"include_usage": True}


def test_streaming_requires_done_marker() -> None:
    spec = benchmark(response_mode="streaming")
    client = Client(
        stream_lines=["data: " + json.dumps({"choices": [{"text": "yes"}]})]
    )

    with pytest.raises(ValueError, match=r"without \[DONE\]"):
        run_model(
            OpenAICompatibleBackend(spec, client),
            spec,
            BenchmarkCase(id="one", input="great", expected="yes"),
            "model-a",
            1,
        )


def test_missing_api_key_environment_variable_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MISSING_API_KEY", raising=False)

    with pytest.raises(ValueError, match="MISSING_API_KEY"):
        OpenAICompatibleBackend(
            benchmark(api_key_env="MISSING_API_KEY"),
            Client(),
        )


def test_health_rejects_missing_configured_model() -> None:
    class MissingModelClient(Client):
        def get(self, url: str, *, headers: dict[str, str], timeout: float) -> Response:
            return Response({"data": [{"id": "model-a"}]})

    with pytest.raises(RuntimeError, match="model-b"):
        OpenAICompatibleBackend(benchmark(), MissingModelClient()).health_check()


def test_warm_execution_uses_warmups_without_unload_requests() -> None:
    spec = benchmark()
    client = Client()

    measurements = execute_benchmark(
        OpenAICompatibleBackend(spec, client),
        spec,
        [BenchmarkCase(id="one", input="great", expected="positive")],
    )

    assert len(measurements) == 2
    assert len(client.requests) == 4
    assert all(
        request["url"].endswith("/v1/completions") for request in client.requests
    )


def test_backend_configuration_and_null_timings_survive_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "do-not-persist")
    dataset_path = tmp_path / "cases.jsonl"
    dataset_path.write_text(
        '{"id":"one","input":"great","expected":"positive"}\n',
        encoding="utf-8",
    )
    document = benchmark(api_key_env="LOCAL_API_KEY").model_dump(mode="json")
    document["dataset"] = dataset_path.name
    benchmark_path = tmp_path / "benchmark.yaml"
    benchmark_path.write_text(yaml.safe_dump(document), encoding="utf-8")
    loaded_spec = load_benchmark(benchmark_path)

    result, run_directory = run_persisted_benchmark(
        OpenAICompatibleBackend(loaded_spec, Client()),
        benchmark_path,
        "unknown",
        tmp_path / "results",
    )
    manifest = load_run_manifest(run_directory / "manifest.json")

    assert result.benchmark_spec.backend.type == "openai_compatible"
    assert all(item.ollama_duration_ns is None for item in result.measurements)
    assert all(item.load_duration_ns is None for item in result.measurements)
    assert manifest.benchmark_spec.backend.api_key_env == "LOCAL_API_KEY"
    assert "do-not-persist" not in (run_directory / "manifest.json").read_text()
    assert "do-not-persist" not in (run_directory / "result.json").read_text()
