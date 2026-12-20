import json
from collections.abc import Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from types import TracebackType
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from themis import runner
from themis.config import BenchmarkCase, BenchmarkSpec
from themis.ollama import OllamaBackend
from themis.persistence import RunPersistence, load_trial_records
from themis.reporting import generate_stored_run_report, render_benchmark_report
from themis.runner import ModelMeasurement, aggregate_performance, run_model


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
    assert measurement.stream_timing.chunk_arrival_offsets_ns == [60]
    assert measurement.stream_timing.streaming_duration_ns is None
    assert measurement.stream_timing.estimated_tpot_ns is None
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


def test_stream_offsets_and_token_estimate_use_different_units() -> None:
    benchmark = make_benchmark()
    client = StreamingClient(
        encode(
            {"response": "one two"},
            {"response": ""},
            {"model": "a"},
            {"response": " "},
            {"response": "three four five"},
            {**final_chunk(""), "eval_count": 5},
        )
    )
    clock = iter([100, 110, 125, 190, 400])
    measurement = run_model(
        OllamaBackend(benchmark, client),
        benchmark,
        BenchmarkCase(id="one", input="q", expected="one two three four five"),
        "model-a",
        1,
        clock_ns=clock.__next__,
    )
    assert measurement.ttft_ns == 10
    assert measurement.client_duration_ns == 300
    assert measurement.is_correct
    timing = measurement.stream_timing
    assert timing.chunk_count == 3
    assert timing.chunk_arrival_offsets_ns == [10, 25, 90]
    assert timing.inter_chunk_latencies_ns == [15, 65]
    assert timing.streaming_duration_ns == 80
    assert timing.estimated_tpot_ns == 20
    # TTFT and the content span are not additional backend phases.
    latency = aggregate_performance([measurement])[0].latency_breakdown
    assert latency.backend_unattributed_ns.median == 200 - 20 - 30 - 40
    assert latency.client_minus_backend_ns.median == 300 - 200
    assert (
        ModelMeasurement.model_validate_json(measurement.model_dump_json())
        == measurement
    )
    invalid = measurement.model_dump()
    invalid["stream_timing"]["chunk_arrival_offsets_ns"] = [10, 100, 90]
    with pytest.raises(ValidationError, match="nondecreasing"):
        ModelMeasurement.model_validate(invalid)


@pytest.mark.parametrize(
    ("parts", "final_text", "tokens", "offsets"),
    [
        ([], "", 0, []),
        ([], "a", 1, []),
        (["a"], "", 2, [10]),
        (["a", "b"], "", None, [10, 20]),
        (["a", "b"], "", 1, [10, 20]),
        (["a", "b", "c"], "", 2, [10, 20, 30]),
        (["a", "b"], "c", 3, [10, 20]),
        (["a", "b"], "", 2, [10, 10]),
    ],
)
def test_insufficient_or_incompatible_tpot_is_unavailable(
    parts: list[str], final_text: str, tokens: int | None, offsets: list[int]
) -> None:
    benchmark = make_benchmark()
    client = StreamingClient(
        encode(
            *({"response": part} for part in parts),
            {**final_chunk(final_text), "eval_count": tokens},
        )
    )
    clock = iter([0, *offsets, *([40] if final_text and not parts else []), 100])
    measurement = run_model(
        OllamaBackend(benchmark, client),
        benchmark,
        BenchmarkCase(id="one", input="q", expected="a"),
        "model-a",
        1,
        clock_ns=clock.__next__,
    )
    assert measurement.ttft_ns == (10 if parts else 40 if final_text else None)
    assert measurement.stream_timing.chunk_arrival_offsets_ns == offsets
    assert measurement.stream_timing.estimated_tpot_ns is None


def test_offline_gaps_pool_samples_not_percentiles_or_incomplete_streams(
    tmp_path: Path,
) -> None:
    benchmark = make_benchmark()
    benchmark.execution.repetitions = 3
    case = BenchmarkCase(id="one", input="q", expected="a")
    store = RunPersistence.create(tmp_path, benchmark, [case], "test")
    measurements = []
    # 19 gaps of 1 ns plus one 100 ns gap. Nearest-rank p95 is 1, not 100.
    for index, offsets in enumerate([list(range(10, 30)), [5, 105]], 1):
        client = StreamingClient(
            encode(
                *({"response": "a"} for _ in offsets),
                {**final_chunk(""), "eval_count": len(offsets)},
            )
        )
        measurements.append(
            run_model(
                OllamaBackend(benchmark, client),
                benchmark,
                case,
                "model-a",
                index,
                record_trial=store.append_trial,
                sequence_index=index,
                clock_ns=iter([0, *offsets, 250]).__next__,
            )
        )
    partial = StreamingClient(encode({"response": "a"}, {"response": "b"}))
    with pytest.raises(ValueError, match="without a final"):
        run_model(
            OllamaBackend(benchmark, partial),
            benchmark,
            case,
            "model-a",
            3,
            record_trial=store.append_trial,
            sequence_index=3,
            clock_ns=iter([0, 1, 999]).__next__,
        )
    records = load_trial_records(store.trials_path)
    assert len(records) == 3
    assert records[-1].status == "failed" and records[-1].measurement is None
    assert [r.measurement for r in records[:2]] == measurements
    report = generate_stored_run_report(store.run_directory)
    group = report.groups[0]
    assert group.failed_trial_count == 1
    assert report.groups[1].streaming is None
    stats = group.streaming
    assert stats == aggregate_performance(measurements)[0].streaming
    assert stats.chunk_count.sample_count == 2
    assert stats.streaming_duration_ns.median == 59.5
    assert stats.estimated_tpot_ns.median == 50.5
    gaps = stats.inter_chunk_latency_ns
    assert (gaps.sample_count, gaps.median, gaps.p95, gaps.maximum) == (20, 1, 1, 100)
    assert "inter-chunk latency (20 gaps)" in render_benchmark_report(report)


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
