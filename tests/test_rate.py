from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event, Lock
from typing import Any

from themis.config import BenchmarkCase, BenchmarkSpec
from themis.ollama import OllamaBackend
from themis.persistence import RunManifest, RunPersistence, load_trial_records
from themis.reporting import BenchmarkReport, build_benchmark_report
from themis.runner import (
    BenchmarkResult,
    TrialRecord,
    aggregate_performance,
    aggregate_quality,
    execute_benchmark,
)


class StubResponse:
    def __init__(self, response_text: str = "yes") -> None:
        self.response_text = response_text

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return {
            "response": self.response_text,
            "total_duration": 20,
            "load_duration": 1,
            "prompt_eval_count": 3,
            "prompt_eval_duration": 10,
            "eval_count": 2,
            "eval_duration": 5,
        }


class FakeClock:
    def __init__(self) -> None:
        self._now_ns = 0
        self._lock = Lock()
        self.sleeps: list[float] = []

    def __call__(self) -> int:
        with self._lock:
            return self._now_ns

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self.sleeps.append(seconds)
            self._now_ns += round(seconds * 1_000_000_000)

    def advance(self, duration_ns: int) -> None:
        with self._lock:
            self._now_ns += duration_ns


class TimedClient:
    def __init__(self, clock: FakeClock, service_duration_ns: int) -> None:
        self.clock = clock
        self.service_duration_ns = service_duration_ns
        self.needs_warmup: dict[str, bool] = {}

    def post(
        self,
        url: str,
        *,
        json: dict[str, Any],
        timeout: float,
    ) -> StubResponse:
        del url, timeout
        model = json["model"]
        if "prompt" not in json:
            self.needs_warmup[model] = True
            return StubResponse("")
        if self.needs_warmup.pop(model, False):
            return StubResponse("")
        self.clock.advance(self.service_duration_ns)
        return StubResponse()


class BoundedClient:
    def __init__(self, expected_concurrency: int) -> None:
        self.expected_concurrency = expected_concurrency
        self.needs_warmup: dict[str, bool] = {}
        self.lock = Lock()
        self.release = Event()
        self.active = 0
        self.maximum_active = 0

    def post(
        self,
        url: str,
        *,
        json: dict[str, Any],
        timeout: float,
    ) -> StubResponse:
        del url, timeout
        model = json["model"]
        if "prompt" not in json:
            self.needs_warmup[model] = True
            return StubResponse("")
        if self.needs_warmup.pop(model, False):
            return StubResponse("")
        with self.lock:
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
            if self.active == self.expected_concurrency:
                self.release.set()
        assert self.release.wait(timeout=1)
        with self.lock:
            self.active -= 1
        return StubResponse()


def make_benchmark(*, rate: float = 2, concurrency: int = 1) -> BenchmarkSpec:
    return BenchmarkSpec.model_validate(
        {
            "name": "rate-test",
            "models": ["model-a", "model-b"],
            "prompt_template": "Classify: {input}",
            "generation": {
                "temperature": 0,
                "max_output_tokens": 8,
                "context_length": 1024,
            },
            "execution": {
                "warmup_runs": 1,
                "repetitions": 1,
                "mode": "warm",
                "client_concurrency": concurrency,
                "request_rate_per_second": rate,
            },
            "dataset": "/tmp/cases.jsonl",
            "scorer": "classification",
        }
    )


def make_cases() -> list[BenchmarkCase]:
    return [
        BenchmarkCase(id="one", input="One", expected="yes"),
        BenchmarkCase(id="two", input="Two", expected="yes"),
        BenchmarkCase(id="three", input="Three", expected="yes"),
    ]


def test_fixed_rate_preserves_targets_and_records_capacity_delay() -> None:
    benchmark = make_benchmark()
    clock = FakeClock()
    records: list[TrialRecord] = []
    walls: dict[tuple[str, int], int] = {}
    peaks: dict[tuple[str, int], int] = {}

    measurements = execute_benchmark(
        OllamaBackend(benchmark, TimedClient(clock, 1_000_000_000)),
        benchmark,
        make_cases(),
        record_trial=records.append,
        model_wall_durations_ns=walls,
        model_peak_in_flight=peaks,
        monotonic_ns=clock,
        sleep=clock.sleep,
    )

    assert [item.sequence_index for item in measurements] == list(range(1, 7))
    assert [item.scheduled_offset_ns for item in measurements] == [
        0,
        500_000_000,
        1_000_000_000,
    ] * 2
    assert [item.scheduling_delay_ns for item in measurements] == [
        0,
        500_000_000,
        1_000_000_000,
    ] * 2
    assert [item.sequence_index for item in records] == list(range(1, 7))
    assert walls == {("model-a", 1): 3_000_000_000, ("model-b", 1): 3_000_000_000}
    assert peaks == {("model-a", 1): 1, ("model-b", 1): 1}

    summaries = aggregate_performance(measurements, walls, peaks)
    assert [summary.offered_requests_per_second for summary in summaries] == [2, 2]
    assert [summary.achieved_requests_per_second for summary in summaries] == [1, 1]
    assert summaries[0].scheduling_delay_ns is not None
    assert summaries[0].scheduling_delay_ns.mean == 500_000_000
    assert summaries[0].scheduling_delay_ns.sample_standard_deviation == 500_000_000
    assert summaries[0].peak_in_flight_requests == 1


def test_fixed_rate_waits_for_each_scheduled_interval() -> None:
    benchmark = make_benchmark(rate=4)
    clock = FakeClock()

    measurements = execute_benchmark(
        OllamaBackend(benchmark, TimedClient(clock, 0)),
        benchmark,
        make_cases(),
        monotonic_ns=clock,
        sleep=clock.sleep,
    )

    assert [item.scheduling_delay_ns for item in measurements] == [0] * 6
    assert clock.sleeps == [0.25, 0.25, 0.25, 0.25]


def test_resumed_fixed_rate_phase_schedules_missing_trials_from_new_segment() -> None:
    benchmark = make_benchmark(rate=2)
    clock = FakeClock()

    measurements = execute_benchmark(
        OllamaBackend(benchmark, TimedClient(clock, 0)),
        benchmark,
        make_cases(),
        monotonic_ns=clock,
        sleep=clock.sleep,
        included_sequence_indices={2, 3},
        execution_segment_id="resume-2",
    )

    assert [item.sequence_index for item in measurements] == [2, 3]
    assert [item.scheduled_offset_ns for item in measurements] == [0, 500_000_000]
    assert [item.execution_segment_id for item in measurements] == [
        "resume-2",
        "resume-2",
    ]


def test_fixed_rate_never_exceeds_maximum_in_flight() -> None:
    benchmark = make_benchmark(rate=1_000_000_000, concurrency=2)
    client = BoundedClient(expected_concurrency=2)
    clock = FakeClock()
    peaks: dict[tuple[str, int], int] = {}

    execute_benchmark(
        OllamaBackend(benchmark, client),
        benchmark,
        make_cases(),
        model_peak_in_flight=peaks,
        monotonic_ns=clock,
        sleep=clock.sleep,
    )

    assert client.maximum_active == 2
    assert peaks == {("model-a", 2): 2, ("model-b", 2): 2}


def test_rate_fields_survive_durable_and_report_round_trips(tmp_path: Path) -> None:
    benchmark = make_benchmark()
    cases = make_cases()
    clock = FakeClock()
    records: list[TrialRecord] = []
    walls: dict[tuple[str, int], int] = {}
    peaks: dict[tuple[str, int], int] = {}
    measurements = execute_benchmark(
        OllamaBackend(benchmark, TimedClient(clock, 1_000_000_000)),
        benchmark,
        cases,
        record_trial=records.append,
        model_wall_durations_ns=walls,
        model_peak_in_flight=peaks,
        monotonic_ns=clock,
        sleep=clock.sleep,
    )
    persistence = RunPersistence.create(
        tmp_path,
        benchmark,
        cases,
        "test-version",
        started_at=datetime(2026, 1, 1, tzinfo=UTC),
        run_id="rate-run",
    )
    for record in records:
        persistence.append_trial(record)

    result = BenchmarkResult(
        schema_version="1.0",
        started_at=datetime(2026, 1, 1, tzinfo=UTC),
        ended_at=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=6),
        benchmark_spec=benchmark,
        cases=cases,
        measurements=measurements,
        quality_summaries=aggregate_quality(measurements),
        performance_summaries=aggregate_performance(measurements, walls, peaks),
    )
    persistence.write_result(result)

    loaded_records = load_trial_records(persistence.trials_path)
    loaded_result = BenchmarkResult.model_validate_json(
        persistence.result_path.read_text(encoding="utf-8")
    )
    manifest = RunManifest.model_validate_json(
        persistence.manifest_path.read_text(encoding="utf-8")
    )
    report = build_benchmark_report(manifest, loaded_records)
    loaded_report = BenchmarkReport.model_validate_json(report.model_dump_json())

    assert loaded_records[1].scheduled_offset_ns == 500_000_000
    assert loaded_records[1].scheduling_delay_ns == 500_000_000
    assert loaded_result.benchmark_spec.execution.request_rate_per_second == 2
    assert loaded_result.performance_summaries[0].peak_in_flight_requests == 1
    assert loaded_report.groups[0].offered_requests_per_second == 2
    assert loaded_report.groups[0].scheduling_delay_ns is not None
    assert loaded_report.groups[0].scheduling_delay_ns.sample_count == 3
    assert loaded_report.groups[0].peak_in_flight_requests == 1
