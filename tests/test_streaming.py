import json
from collections.abc import Iterator
from contextlib import AbstractContextManager
from types import TracebackType
from typing import Any

import httpx
import pytest

from themis import runner
from themis.config import BenchmarkCase, BenchmarkSpec
from themis.ollama import OllamaBackend
from themis.runner import run_model


class StreamResponse:
    def __init__(
        self,
        lines: list[str],
        error: Exception | None = None,
    ) -> None:
        self.lines = lines
        self.error = error

    def raise_for_status(self) -> None:
        if self.error is not None:
            raise self.error

    def iter_lines(self) -> Iterator[str]:
        yield from self.lines


class StreamContext(AbstractContextManager[StreamResponse]):
    def __init__(self, response: StreamResponse) -> None:
        self.response = response

    def __enter__(self) -> StreamResponse:
        return self.response

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None


class StreamingClient:
    def __init__(
        self,
        lines: list[str],
        error: Exception | None = None,
    ) -> None:
        self.lines = lines
        self.error = error
        self.requests: list[dict[str, Any]] = []

    def stream(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any],
        timeout: float,
    ) -> StreamContext:
        self.requests.append(
            {"method": method, "url": url, "json": json, "timeout": timeout}
        )
        return StreamContext(StreamResponse(self.lines, self.error))


def make_benchmark() -> BenchmarkSpec:
    return BenchmarkSpec.model_validate(
        {
            "name": "stream-test",
            "models": ["model-a", "model-b"],
            "prompt_template": "Classify: {input}",
            "generation": {
                "temperature": 0.0,
                "max_output_tokens": 8,
                "context_length": 4096,
            },
            "execution": {"warmup_runs": 0, "repetitions": 1, "mode": "cold"},
            "dataset": "cases.jsonl",
            "scorer": "classification",
            "response_mode": "streaming",
        }
    )


def final_chunk(response: str = "tive") -> dict[str, Any]:
    return {
        "response": response,
        "done": True,
        "total_duration": 200,
        "load_duration": 20,
        "prompt_eval_count": 3,
        "prompt_eval_duration": 30,
        "eval_count": 2,
        "eval_duration": 40,
    }


def encode(*chunks: dict[str, Any]) -> list[str]:
    return [json.dumps(chunk) for chunk in chunks]


def test_streaming_reconstructs_response_and_measures_first_nonempty_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = StreamingClient(
        encode(
            {"response": "", "done": False},
            {"response": "posi", "done": False},
            final_chunk(),
        )
    )
    times = iter([100, 160, 300])
    monkeypatch.setattr(runner.time, "perf_counter_ns", lambda: next(times))

    benchmark = make_benchmark()
    measurement = run_model(
        OllamaBackend(benchmark, client),
        benchmark,
        BenchmarkCase(id="one", input="Good", expected="positive"),
        "model-a",
        1,
    )

    assert measurement.response_text == "positive"
    assert measurement.is_correct is True
    assert measurement.ttft_ns == 60
    assert measurement.client_duration_ns == 200
    assert measurement.output_token_count == 2
    assert measurement.raw_response["stream_chunks"][0]["response"] == ""
    assert client.requests[0]["json"]["stream"] is True


def test_streaming_ignores_empty_chunks_when_measuring_ttft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = StreamingClient(
        encode(
            {"response": "", "done": False},
            {"response": "yes", "done": False},
            final_chunk(""),
        )
    )
    times = iter([10, 40, 70])
    monkeypatch.setattr(runner.time, "perf_counter_ns", lambda: next(times))

    benchmark = make_benchmark()
    measurement = run_model(
        OllamaBackend(benchmark, client),
        benchmark,
        BenchmarkCase(id="one", input="Question", expected="yes"),
        "model-a",
        1,
    )

    assert measurement.ttft_ns == 30
    assert measurement.response_text == "yes"


def test_streaming_rejects_malformed_json() -> None:
    client = StreamingClient(["not-json"])

    with pytest.raises(json.JSONDecodeError):
        run_model(
            OllamaBackend(benchmark := make_benchmark(), client),
            benchmark,
            BenchmarkCase(id="one", input="Question", expected="yes"),
            "model-a",
            1,
        )


def test_streaming_requires_final_done_chunk() -> None:
    client = StreamingClient(encode({"response": "yes", "done": False}))

    with pytest.raises(ValueError, match="final done chunk"):
        run_model(
            OllamaBackend(benchmark := make_benchmark(), client),
            benchmark,
            BenchmarkCase(id="one", input="Question", expected="yes"),
            "model-a",
            1,
        )


def test_streaming_propagates_http_failure() -> None:
    request = httpx.Request("POST", "http://127.0.0.1:11434/api/generate")
    response = httpx.Response(500, request=request)
    error = httpx.HTTPStatusError("server error", request=request, response=response)
    client = StreamingClient([], error)

    with pytest.raises(httpx.HTTPStatusError):
        run_model(
            OllamaBackend(benchmark := make_benchmark(), client),
            benchmark,
            BenchmarkCase(id="one", input="Question", expected="yes"),
            "model-a",
            1,
        )
