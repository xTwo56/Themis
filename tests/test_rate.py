from datetime import UTC, datetime, timedelta
from pathlib import Path
from random import Random
from threading import Event, Lock
from typing import Any

import pytest
from pydantic import ValidationError

from themis import persistence, runner
from themis.arrivals import plan_arrivals, realized_scheduled_rate, traffic_period
from themis.config import BenchmarkCase, BenchmarkSpec, ExecutionConfig
from themis.ollama import OllamaBackend
from themis.persistence import (
    RunManifest,
    RunPersistence,
    load_run_manifest,
    load_trial_records,
    resume_persisted_benchmark,
    run_resolved_benchmark,
)
from themis.reporting import (
    BenchmarkReport,
    build_benchmark_report,
    generate_stored_run_report,
    render_benchmark_report,
)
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


def make_benchmark(
    *, rate: float | None = 2, concurrency: int = 1, **arrival: object
) -> BenchmarkSpec:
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
                **arrival,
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


BURST = {
    "base_rate_per_second": 1,
    "burst_rate_per_second": 4,
    "base_duration_seconds": 1,
    "burst_duration_seconds": 0.5,
}


def burst_benchmark(seed: int = 0, concurrency: int = 1) -> BenchmarkSpec:
    return make_benchmark(
        rate=None,
        concurrency=concurrency,
        arrival_distribution="bursty",
        arrival_seed=seed,
        burst=BURST,
    )


@pytest.mark.parametrize("field", BURST)
@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True])
def test_burst_rejects_invalid_period_parameters(field: str, value: float) -> None:
    with pytest.raises(ValidationError):
        make_benchmark(
            rate=None, arrival_distribution="bursty", burst={**BURST, field: value}
        )


@pytest.mark.parametrize(
    "override",
    [
        {"burst": {**BURST, "burst_rate_per_second": 1}},
        {"burst": {**BURST, "burst_rate_per_second": 0.5}},
        {"burst": None},
        {"arrival_distribution": "poisson"},
        {"request_rate_per_second": 2},
        {"gamma_shape": 2},
        {"mode": "cold", "warmup_runs": 0},
        {"client_concurrency_levels": [1, 2]},
    ],
)
def test_burst_rejects_incompatible_execution(override: dict[str, object]) -> None:
    document = burst_benchmark().execution.model_dump()
    document.pop("client_concurrency")
    with pytest.raises(ValidationError):
        ExecutionConfig.model_validate({**document, **override})


def test_burst_boundaries_and_skipped_cycles(monkeypatch: pytest.MonkeyPatch) -> None:
    execution = burst_benchmark().execution
    assert execution.resolved_request_rate_per_second == 2
    assert "request_rate_per_second" not in execution.model_dump()
    # Each cycle consumes 3 units of intensity, 1 in base and 2 in burst.
    gaps = iter([0.5, 0.5, 1, 1, 7.5])
    monkeypatch.setattr(Random, "expovariate", lambda self, rate: next(gaps))
    offsets = plan_arrivals(execution, 6)
    assert offsets == [0, 500000000, 1000000000, 1250000000, 1500000000, 5625000000]
    labels = [traffic_period(execution.burst, offset) for offset in offsets]
    assert [(label.period, label.cycle_index) for label in labels] == [
        ("base", 0),
        ("base", 0),
        ("burst", 0),
        ("burst", 0),
        ("base", 1),
        ("burst", 3),
    ]


def test_seeded_burst_schedule_and_client_backpressure() -> None:
    benchmark = burst_benchmark()
    offsets = plan_arrivals(benchmark.execution, 3)
    assert offsets == plan_arrivals(burst_benchmark().execution, 3)
    assert offsets != plan_arrivals(burst_benchmark(seed=1).execution, 3)
    assert plan_arrivals(benchmark.execution, 0) == []
    clock = FakeClock()
    records = []
    walls = {}
    measurements = execute_benchmark(
        OllamaBackend(benchmark, TimedClient(clock, 2_000_000_000)),
        benchmark,
        make_cases(),
        monotonic_ns=clock,
        sleep=clock.sleep,
        record_trial=records.append,
        model_wall_durations_ns=walls,
    )
    assert [r.scheduled_offset_ns for r in records] == offsets * 2
    assert [r.traffic_period.period for r in records] == ["base", "burst", "base"] * 2
    assert [r.traffic_period.cycle_index for r in records] == [0, 0, 1] * 2
    assert records[1].scheduling_delay_ns == 2_000_000_000 - offsets[1]
    summary = aggregate_performance(measurements, walls)[0]
    assert summary.offered_requests_per_second == 2
    assert summary.achieved_requests_per_second == 0.5
    assert (
        summary.traffic_periods.burst.scheduling_delay_ns.mean
        == records[1].scheduling_delay_ns
    )
    assert summary.traffic_periods.base.total_trial_count == 2
    assert summary.traffic_periods.base.ttft_ns is None


def test_resume_preserves_burst_period_and_cycle_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = burst_benchmark()
    benchmark.dataset = str(tmp_path / "unused.jsonl")
    clock = FakeClock()
    backend = OllamaBackend(benchmark, TimedClient(clock, 0))

    def interrupt(_: float) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_resolved_benchmark(
            backend,
            benchmark,
            make_cases(),
            "test",
            tmp_path,
            run_id="burst",
            monotonic_ns=clock,
            sleep=interrupt,
        )
    directory = tmp_path / "burst"
    manifest = load_run_manifest(directory / "manifest.json")
    periods = manifest.traffic_periods
    assert [p.original_offset_ns for p in periods] == manifest.arrival_offsets_ns
    assert [(p.period, p.cycle_index) for p in periods] == [
        ("base", 0),
        ("burst", 0),
        ("base", 1),
    ]
    partial = generate_stored_run_report(directory)
    assert partial.groups[0].traffic_periods.burst is None
    assert partial.groups[1].traffic_periods.base is None
    assert "burst: n/a" in render_benchmark_report(partial)
    invalid = manifest.model_dump()
    invalid["traffic_periods"][1]["cycle_index"] += 1
    with pytest.raises(ValidationError, match="traffic periods"):
        RunManifest.model_validate(invalid)
    monkeypatch.setattr(runner, "plan_arrivals", lambda *_: pytest.fail("resampled"))
    clock.advance(10_000_000_000)
    result = resume_persisted_benchmark(
        backend, directory, monotonic_ns=clock, sleep=clock.sleep
    )
    records = load_trial_records(directory / "trials.jsonl")
    assert [record.traffic_period for record in records] == periods * 2
    assert [m.traffic_period for m in result.measurements] == periods * 2
    assert records[1].scheduled_offset_ns == 0
    assert (
        records[2].scheduled_offset_ns
        == periods[2].original_offset_ns - periods[1].original_offset_ns
    )
    assert (
        BenchmarkResult.model_validate_json((directory / "result.json").read_bytes())
        == result
    )
    report = generate_stored_run_report(directory)
    assert BenchmarkReport.model_validate_json(report.model_dump_json()) == report
    assert (
        report.groups[0].traffic_periods
        == result.performance_summaries[0].traffic_periods
    )
    assert report.groups[0].traffic_periods.burst.total_trial_count == 1
    assert report.groups[0].traffic_periods.base.total_trial_count == 2
    assert (
        report.groups[0].latency_breakdown
        == result.performance_summaries[0].latency_breakdown
    )


def test_burst_failure_and_ttft_by_scheduled_period(tmp_path: Path) -> None:
    benchmark = burst_benchmark()
    clock = FakeClock()
    store = RunPersistence.create(tmp_path, benchmark, make_cases(), "test")

    class FailingClient(TimedClient):
        def post(
            self, url: str, *, json: dict[str, Any], timeout: float
        ) -> StubResponse:
            if json.get("prompt") == "Classify: Two":
                raise RuntimeError("burst failure")
            return super().post(url, json=json, timeout=timeout)

    with pytest.raises(RuntimeError, match="burst failure"):
        execute_benchmark(
            OllamaBackend(benchmark, FailingClient(clock, 2_000_000_000)),
            benchmark,
            make_cases(),
            record_trial=store.append_trial,
            monotonic_ns=clock,
            sleep=clock.sleep,
            included_sequence_indices={1, 2},
        )
    records = load_trial_records(store.trials_path)
    assert records[1].traffic_period.period == "burst"
    assert records[1].scheduling_delay_ns > 0
    records[0].measurement.ttft_ns = 17
    group = build_benchmark_report(store.manifest, records).groups[0]
    assert group.failure_rate == 0.5
    assert group.latency_breakdown.scheduling_delay_ns.sample_count == 2
    assert group.latency_breakdown.scheduled_to_completion_ns.sample_count == 1
    assert group.traffic_periods.base.ttft_ns.median == 17
    assert group.traffic_periods.base.failure_rate == 0
    burst = group.traffic_periods.burst
    assert burst.failure_rate == 1
    assert burst.client_duration_ns is None and burst.ttft_ns is None
    assert burst.scheduling_delay_ns.mean == records[1].scheduling_delay_ns


@pytest.mark.parametrize(
    "options",
    [
        {"arrival_distribution": "unknown"},
        {"arrival_distribution": "gamma"},
        {"arrival_distribution": "gamma", "gamma_shape": 0},
        {"arrival_distribution": "gamma", "gamma_shape": -1},
        {"arrival_distribution": "gamma", "gamma_shape": float("inf")},
        {"arrival_distribution": "gamma", "gamma_shape": float("nan")},
        {"arrival_distribution": "gamma", "gamma_shape": True},
        {"arrival_distribution": "poisson", "gamma_shape": 1},
        {"arrival_seed": "123"},
        {"request_rate_per_second": float("inf")},
        {"request_rate_per_second": None, "arrival_distribution": "poisson"},
    ],
)
def test_invalid_arrival_settings(options: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        make_benchmark(**options)


@pytest.mark.parametrize("distribution", ["poisson", "gamma"])
def test_seeded_arrivals_use_mean_rate_and_not_completion_time(
    distribution: str,
) -> None:
    settings = {"gamma_shape": 2.5} if distribution == "gamma" else {}
    benchmark = make_benchmark(
        rate=4, arrival_distribution=distribution, arrival_seed=43, **settings
    )
    rng = Random(43)
    expected = [0]
    elapsed = 0.0
    for _ in range(2):
        elapsed += (
            rng.expovariate(4)
            if distribution == "poisson"
            else rng.gammavariate(2.5, 0.1)
        )
        expected.append(round(elapsed * 1e9))
    assert plan_arrivals(benchmark.execution, 3) == expected
    assert (
        plan_arrivals(benchmark.execution.model_copy(update={"arrival_seed": 44}), 3)
        != expected
    )
    for duration in (0, 10_000_000_000):
        clock = FakeClock()
        measurements = execute_benchmark(
            OllamaBackend(benchmark, TimedClient(clock, duration)),
            benchmark,
            make_cases(),
            monotonic_ns=clock,
            sleep=clock.sleep,
        )
        assert [m.scheduled_offset_ns for m in measurements] == expected * 2
        assert [m.scheduling_delay_ns for m in measurements] == [
            max(0, i * duration - offset) for i, offset in enumerate(expected)
        ] * 2
        summary = aggregate_performance(measurements)[0]
        assert summary.offered_requests_per_second == 4
        assert summary.realized_scheduled_requests_per_second == pytest.approx(
            2e9 / expected[-1]
        )


def test_closed_loop_and_default_arrival_compatibility() -> None:
    closed = ExecutionConfig(warmup_runs=1, repetitions=1)
    assert plan_arrivals(closed, 8) is None
    fixed = make_benchmark(rate=3).execution
    assert fixed.arrival_distribution == "deterministic"
    assert "arrival_distribution" not in fixed.model_dump()
    assert plan_arrivals(fixed, 4) == [0, 333333333, 666666667, 1000000000]
    assert realized_scheduled_rate([("a", 0), ("b", 0)]) is None
    assert realized_scheduled_rate([("a", 0), ("a", 0)]) is None
    assert (
        realized_scheduled_rate(
            [("a", 500000000), ("a", 0), ("b", 0), ("b", 1500000000)]
        )
        == 1
    )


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


@pytest.mark.parametrize(
    "distribution", ["deterministic", "poisson", "gamma", "bursty"]
)
def test_fixed_rate_never_exceeds_maximum_in_flight(distribution: str) -> None:
    benchmark = (
        burst_benchmark(concurrency=2)
        if distribution == "bursty"
        else make_benchmark(
            rate=1_000_000_000,
            concurrency=2,
            arrival_distribution=distribution,
            gamma_shape=0.5 if distribution == "gamma" else None,
        )
    )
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


def test_noncontiguous_remaining_trials_preserve_original_gaps() -> None:
    benchmark = make_benchmark(arrival_distribution="poisson", arrival_seed=10)
    clock = FakeClock()
    offsets = plan_arrivals(benchmark.execution, 3)
    measurements = execute_benchmark(
        OllamaBackend(benchmark, TimedClient(clock, 0)),
        benchmark,
        make_cases(),
        included_sequence_indices={1, 3, 5},
        execution_segment_id="resume-2",
        monotonic_ns=clock,
        sleep=clock.sleep,
    )
    assert [m.scheduled_offset_ns for m in measurements] == [0, offsets[2], 0]


def test_resume_rejects_conflicting_arrival_before_inference(tmp_path: Path) -> None:
    benchmark = make_benchmark(arrival_distribution="poisson")
    benchmark.dataset = str(tmp_path / "cases.jsonl")
    store = RunPersistence.create(tmp_path, benchmark, make_cases(), "test")
    clock = FakeClock()
    client = TimedClient(clock, 0)
    backend = OllamaBackend(benchmark, client)
    records = []
    execute_benchmark(
        backend,
        benchmark,
        make_cases(),
        record_trial=records.append,
        monotonic_ns=clock,
        sleep=clock.sleep,
    )
    record = records[1]
    record.scheduled_offset_ns += 1
    record.measurement.scheduled_offset_ns = record.scheduled_offset_ns
    store.append_trial(record)
    store.mark_interrupted(KeyboardInterrupt())
    client.needs_warmup.clear()
    with pytest.raises(ValueError, match="conflicts with the stored arrival schedule"):
        resume_persisted_benchmark(
            backend, store.run_directory, monotonic_ns=clock, sleep=clock.sleep
        )
    assert not client.needs_warmup
    assert load_run_manifest(store.manifest_path).status == "interrupted"


def test_interrupted_gamma_run_replays_persisted_schedule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = make_benchmark(
        arrival_distribution="gamma", arrival_seed=43, gamma_shape=2.5
    )
    benchmark.dataset = str(tmp_path / "cases.jsonl")
    clock = FakeClock()
    backend = OllamaBackend(benchmark, TimedClient(clock, 0))
    directory = tmp_path / "gamma"

    def interrupt(_: float) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_resolved_benchmark(
            backend,
            benchmark,
            make_cases(),
            "test",
            tmp_path,
            run_id="gamma",
            monotonic_ns=clock,
            sleep=interrupt,
        )
    manifest = load_run_manifest(directory / "manifest.json")
    assert manifest.status == "interrupted"
    assert manifest.benchmark_spec.execution == benchmark.execution
    offsets = manifest.arrival_offsets_ns
    assert offsets == plan_arrivals(benchmark.execution, 3)
    assert len(load_trial_records(directory / "trials.jsonl")) == 1
    for bad in (None, [0, 1], [1, 2, 3], [0, 5, 4]):
        with pytest.raises(ValidationError, match="arrival schedule"):
            RunManifest.model_validate(
                {**manifest.model_dump(), "arrival_offsets_ns": bad}
            )

    def no_generation(*args: object) -> None:
        pytest.fail("resampling persisted arrivals")

    monkeypatch.setattr(runner, "plan_arrivals", no_generation)
    monkeypatch.setattr(persistence, "plan_arrivals", no_generation)
    clock.advance(100_000_000_000)
    result = resume_persisted_benchmark(
        backend, directory, monotonic_ns=clock, sleep=clock.sleep
    )
    remaining_gap = offsets[2] - offsets[1]
    assert [m.scheduled_offset_ns for m in result.measurements] == [
        0,
        0,
        remaining_gap,
        *offsets,
    ]
    assert all(m.scheduling_delay_ns == 0 for m in result.measurements)
    assert load_run_manifest(directory / "manifest.json").arrival_offsets_ns == offsets
    assert (
        BenchmarkResult.model_validate_json((directory / "result.json").read_bytes())
        == result
    )
    report = generate_stored_run_report(directory)
    assert "gamma scheduled" in render_benchmark_report(report)
    assert report.groups[0].arrival_distribution == "gamma"
    assert report.groups[0].scheduling_delay_ns.sample_count == 3
    assert report.groups[0].realized_scheduled_requests_per_second == pytest.approx(
        1e9 / remaining_gap
    )
    assert report.groups[1].realized_scheduled_requests_per_second == pytest.approx(
        2e9 / offsets[2]
    )
    for group, summary in zip(report.groups, result.performance_summaries, strict=True):
        assert (
            group.realized_scheduled_requests_per_second
            == summary.realized_scheduled_requests_per_second
        )
        assert (
            group.achieved_requests_per_second == summary.achieved_requests_per_second
        )


def test_rate_fields_survive_durable_and_report_round_trips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = make_benchmark()
    cases = make_cases()
    clock = FakeClock()
    monkeypatch.setattr(runner.time, "perf_counter_ns", clock)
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
    latency = loaded_report.groups[0].latency_breakdown
    assert latency == loaded_result.performance_summaries[0].latency_breakdown
    assert latency.scheduling_delay_ns.median == 500_000_000
    assert latency.request_latency_ns.median == 1_000_000_000
    assert latency.scheduled_to_completion_ns.median == 1_500_000_000
    assert latency.scheduled_to_completion_ns.p95 == 2_000_000_000
    assert latency.client_minus_backend_ns.median == 999_999_980
    assert loaded_report.groups[0].peak_in_flight_requests == 1
    legacy = RunManifest.model_validate_json(
        manifest.model_dump_json(exclude={"arrival_offsets_ns"})
    )
    assert legacy.arrival_offsets_ns is None
    assert build_benchmark_report(legacy, loaded_records).groups == report.groups
