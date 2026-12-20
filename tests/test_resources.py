from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from typing import Any

import pytest

from themis.arrivals import TrafficPeriod
from themis.config import BenchmarkCase, BenchmarkSpec
from themis.ollama import OllamaBackend
from themis.persistence import (
    RunPersistence,
    load_resource_samples,
)
from themis.reporting import (
    BenchmarkReport,
    build_model_groups,
    generate_stored_run_report,
    render_benchmark_report,
)
from themis.resources import (
    GpuDeviceSample,
    ResourceSample,
    ResourceSampler,
    aggregate_resources,
)
from themis.runner import (
    BenchmarkResult,
    ModelMeasurement,
    TrialRecord,
    execute_benchmark,
)


class StubResponse:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return {
            "response": "yes",
            "total_duration": 20,
            "load_duration": 1,
            "prompt_eval_count": 3,
            "prompt_eval_duration": 10,
            "eval_count": 2,
            "eval_duration": 5,
        }


class LifecycleClient:
    def __init__(self, events: list[tuple[str, str]], *, fail: bool = False) -> None:
        self.events = events
        self.fail = fail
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
            self.events.append((model, "unload"))
            self.needs_warmup[model] = True
            return StubResponse()
        if self.needs_warmup.pop(model, False):
            self.events.append((model, "warmup"))
            return StubResponse()
        self.events.append((model, "measured"))
        if self.fail:
            raise RuntimeError("inference failed")
        return StubResponse()


class FakeSampler:
    def __init__(
        self,
        events: list[tuple[str, str]],
        model: str,
        concurrency: int,
        rate: float | None,
        recorder: Any,
    ) -> None:
        self.events = events
        self.model = model
        self.concurrency = concurrency
        self.rate = rate
        self.recorder = recorder

    def start(self) -> None:
        self.events.append((self.model, "sampler-start"))
        self.recorder(
            resource_sample(
                model=self.model,
                concurrency=self.concurrency,
                rate=self.rate,
            )
        )

    def stop(self) -> None:
        self.events.append((self.model, "sampler-stop"))


def resource_sample(
    *,
    model: str = "model-a",
    concurrency: int = 1,
    rate: float | None = None,
    cpu: float = 25,
    ram: int = 1_000,
    rss: int = 100,
    timestamp: datetime | None = None,
) -> ResourceSample:
    return ResourceSample(
        schema_version="1.0",
        timestamp=timestamp or datetime(2026, 1, 1, tzinfo=UTC),
        model_name=model,
        client_concurrency=concurrency,
        request_rate_per_second=rate,
        system_cpu_percent=cpu,
        system_ram_used_bytes=ram,
        process_rss_bytes=rss,
    )


def make_benchmark(
    *,
    levels: list[int] | None = None,
    rate: float | None = None,
) -> BenchmarkSpec:
    execution: dict[str, Any] = {
        "warmup_runs": 1,
        "repetitions": 1,
        "mode": "warm",
    }
    if levels is not None:
        execution["client_concurrency_levels"] = levels
    else:
        execution["client_concurrency"] = 2
    if rate is not None:
        execution["request_rate_per_second"] = rate
    return BenchmarkSpec.model_validate(
        {
            "name": "resources-test",
            "models": ["model-a", "model-b"],
            "prompt_template": "Classify: {input}",
            "generation": {
                "temperature": 0,
                "max_output_tokens": 8,
                "context_length": 1024,
            },
            "execution": execution,
            "resources": {"enabled": True, "sample_interval_seconds": 0.25},
            "dataset": "/tmp/cases.jsonl",
            "scorer": "classification",
        }
    )


def cases() -> list[BenchmarkCase]:
    return [BenchmarkCase(id="one", input="One", expected="yes")]


def test_monitoring_wraps_only_measured_sweep_phases() -> None:
    events: list[tuple[str, str]] = []
    samples: list[ResourceSample] = []
    benchmark = make_benchmark(levels=[1, 2])

    execute_benchmark(
        OllamaBackend(benchmark, LifecycleClient(events)),
        benchmark,
        cases(),
        resource_samples=samples,
        resource_sampler_factory=lambda model, concurrency, rate, recorder: FakeSampler(
            events, model, concurrency, rate, recorder
        ),
    )

    assert len(samples) == 4
    assert [(sample.model_name, sample.client_concurrency) for sample in samples] == [
        ("model-a", 1),
        ("model-a", 2),
        ("model-b", 1),
        ("model-b", 2),
    ]
    for model in benchmark.models:
        model_events = [event for event_model, event in events if event_model == model]
        assert (
            model_events
            == [
                "unload",
                "warmup",
                "sampler-start",
                "measured",
                "sampler-stop",
                "unload",
            ]
            * 2
        )


def test_monitoring_tags_fixed_rate_and_stops_after_failure() -> None:
    events: list[tuple[str, str]] = []
    samples: list[ResourceSample] = []
    benchmark = make_benchmark(rate=5)

    with pytest.raises(RuntimeError, match="inference failed"):
        execute_benchmark(
            OllamaBackend(benchmark, LifecycleClient(events, fail=True)),
            benchmark,
            cases(),
            resource_samples=samples,
            resource_sampler_factory=lambda model, concurrency, rate, recorder: (
                FakeSampler(events, model, concurrency, rate, recorder)
            ),
            execution_segment_id="resume-2",
        )

    assert len(samples) == 1
    assert samples[0].request_rate_per_second == 5
    assert samples[0].execution_segment_id == "resume-2"
    assert events == [
        ("model-a", "unload"),
        ("model-a", "warmup"),
        ("model-a", "sampler-start"),
        ("model-a", "measured"),
        ("model-a", "sampler-stop"),
        ("model-a", "unload"),
    ]


def test_resource_sampler_accepts_injected_collection_and_timing() -> None:
    recorded = Event()
    samples: list[ResourceSample] = []
    timestamp = datetime(2026, 2, 3, 4, 5, tzinfo=UTC)

    def record(sample: ResourceSample) -> None:
        samples.append(sample)
        recorded.set()

    sampler = ResourceSampler(
        model_name="model-a",
        client_concurrency=3,
        request_rate_per_second=7,
        interval_seconds=10,
        recorder=record,
        collector=lambda: (12.5, 2_000, 300),
        timestamp=lambda: timestamp,
    )
    sampler.start()
    assert recorded.wait(timeout=1)
    sampler.stop()

    assert samples == [
        resource_sample(
            concurrency=3,
            rate=7,
            cpu=12.5,
            ram=2_000,
            rss=300,
            timestamp=timestamp,
        )
    ]


def test_resource_aggregation_calculates_phase_mean_and_peak() -> None:
    summaries = aggregate_resources(
        [
            resource_sample(cpu=10, ram=100, rss=10),
            resource_sample(cpu=30, ram=300, rss=30),
            resource_sample(model="model-b", cpu=50, ram=500, rss=50),
        ]
    )

    assert len(summaries) == 2
    assert summaries[0].sample_count == 2
    assert summaries[0].system_cpu_percent.mean == 20
    assert summaries[0].system_cpu_percent.peak == 30
    assert summaries[0].system_ram_used_bytes.mean == 200
    assert summaries[0].process_rss_bytes.peak == 30

    result = BenchmarkResult(
        schema_version="1.0",
        started_at=datetime(2026, 1, 1, tzinfo=UTC),
        ended_at=datetime(2026, 1, 1, tzinfo=UTC),
        benchmark_spec=make_benchmark(),
        cases=cases(),
        measurements=[],
        quality_summaries=[],
        performance_summaries=[],
        resource_summaries=summaries,
    )
    round_trip = BenchmarkResult.model_validate_json(result.model_dump_json())
    assert round_trip.resource_summaries == summaries


def test_resources_are_durable_and_regenerate_report_offline(tmp_path: Path) -> None:
    benchmark = make_benchmark(rate=5)
    store = RunPersistence.create(
        tmp_path,
        benchmark,
        cases(),
        "test-version",
        run_id="resource-run",
        started_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    samples = [
        resource_sample(concurrency=2, rate=5, cpu=10, ram=100, rss=10),
        resource_sample(
            concurrency=2,
            rate=5,
            cpu=30,
            ram=300,
            rss=30,
            timestamp=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=1),
        ),
    ]
    for sample in samples:
        store.append_resource(sample)

    loaded = load_resource_samples(store.resources_path)
    report = generate_stored_run_report(store.run_directory)
    round_trip = BenchmarkReport.model_validate_json(report.model_dump_json())

    assert loaded == samples
    assert store.manifest.benchmark_spec.resources.enabled is True
    assert store.manifest.benchmark_spec.resources.sample_interval_seconds == 0.25
    assert round_trip.groups[0].resource_summary is not None
    assert round_trip.groups[0].resource_summary.system_cpu_percent.mean == 20
    assert round_trip.groups[0].resource_summary.system_cpu_percent.peak == 30


def test_disabled_monitoring_creates_no_resource_file(tmp_path: Path) -> None:
    document = make_benchmark().model_dump()
    document["resources"] = {"enabled": False, "sample_interval_seconds": 0.5}
    benchmark = BenchmarkSpec.model_validate(document)
    store = RunPersistence.create(
        tmp_path,
        benchmark,
        cases(),
        "test-version",
        run_id="disabled-run",
    )

    assert not store.resources_path.exists()
    assert load_resource_samples(store.resources_path) == []


def test_resource_loader_reports_malformed_line_number(tmp_path: Path) -> None:
    path = tmp_path / "resources.jsonl"
    path.write_text(resource_sample().model_dump_json() + "\nnot-json\n")

    with pytest.raises(ValueError, match="resource sample at line 2"):
        load_resource_samples(path)


def timed_trial(
    index: int, *, segment: str = "initial", failed: bool = False
) -> TrialRecord:
    start = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=index - 1)
    identity = {
        "model_name": "model-a",
        "case_id": "one",
        "repetition": index,
        "sequence_index": index,
        "client_concurrency": 2,
        "request_rate_per_second": 5.0,
        "execution_segment_id": segment,
        "scheduled_offset_ns": (index - 1) * 200_000_000,
        "scheduling_delay_ns": index - 1,
    }
    return TrialRecord(
        **identity,
        schema_version="1.0",
        execution_mode="warm",
        started_at=start,
        finished_at=start + timedelta(seconds=1),
        status="failed" if failed else "succeeded",
        error={"error_type": "RuntimeError", "message": "failed"} if failed else None,
        measurement=None
        if failed
        else ModelMeasurement(
            **identity,
            response_text="yes",
            raw_response={},
            is_correct=True,
            client_duration_ns=index * 100,
            ttft_ns=None if index == 2 else index * 10,
            prompt_token_count=2,
            prompt_duration_ns=1_000_000_000,
            output_token_count=5 - index,
            output_duration_ns=1_000_000_000,
        ),
    )


def timed_sample(
    seconds: float, cpu: float, *, segment: str = "initial"
) -> ResourceSample:
    sample = resource_sample(
        concurrency=2,
        rate=5,
        cpu=cpu,
        ram=int(100 - cpu),
        timestamp=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=seconds),
    )
    sample.execution_segment_id = segment
    return sample


def test_offline_correlations_use_trial_means_and_pairwise_coverage(
    tmp_path: Path,
) -> None:
    benchmark = make_benchmark(rate=5)
    benchmark.execution.repetitions = 5
    store = RunPersistence.create(tmp_path, benchmark, cases(), "offline")
    for index in (2, 1, 3, 4, 5):
        store.append_trial(timed_trial(index, failed=index == 5))
    # Window means are 10, 20, 30, missing, 50 (failure). Samples at the
    # finish belong to the next trial. Do not borrow readings across gaps.
    for seconds, cpu in [
        (5, 1),
        (4, 50),
        (2, 30),
        (1, 20),
        (0.5, 15),
        (0, 5),
        (-1, 90),
    ]:
        store.append_resource(timed_sample(seconds, cpu))
    report = generate_stored_run_report(store.run_directory)
    assert BenchmarkReport.model_validate_json(report.model_dump_json()) == report
    (segment,) = report.groups[0].resource_correlations
    assert segment.scope == "benchmark_host"
    assert (segment.trial_count, segment.sampled_trial_count) == (5, 4)
    cpu, ram, rss = segment.metrics
    assert cpu.client_duration_ns.coefficient == pytest.approx(1)
    assert cpu.client_duration_ns.paired_count == 3
    assert cpu.client_duration_ns.coverage == 0.6
    assert cpu.ttft_ns.paired_count == 2
    assert cpu.ttft_ns.coefficient == pytest.approx(1)
    assert cpu.output_tokens_per_second.coefficient == pytest.approx(-1)
    assert cpu.scheduling_delay_ns.coefficient == pytest.approx(1)
    assert cpu.scheduling_delay_ns.paired_count == 4
    assert ram.client_duration_ns.coefficient == pytest.approx(-1)
    assert rss.client_duration_ns.coefficient is None
    assert cpu.prompt_tokens_per_second.coefficient is None
    assert "Pearson r (benchmark_host, initial)" in render_benchmark_report(report)
    assert report.groups[1].resource_correlations is None


def test_resource_pairs_isolate_devices_segments_and_phase_keys() -> None:
    benchmark = make_benchmark(rate=5)
    records = [timed_trial(i) for i in (1, 2, 3)]
    records.extend(timed_trial(i, segment="resume-2") for i in (1, 2, 3))
    samples = [timed_sample(i, 10 * i) for i in range(3)]
    for i, sample in enumerate(samples):
        sample.gpu_devices = [
            GpuDeviceSample(
                device_id=str(device),
                name="same gpu",
                utilization_percent=util,
                vram_used_bytes=int(100 - util),
                vram_total_bytes=100,
            )
            for device, util in enumerate((10 * i, 100 - 10 * i))
            if device == 0 or i != 1
        ]
    samples.extend(
        [
            timed_sample(0, 30, segment="resume-2"),
            timed_sample(1, 20, segment="resume-2"),
            timed_sample(0, 99).model_copy(update={"model_name": "model-b"}),
            timed_sample(0, 99).model_copy(update={"client_concurrency": 1}),
            timed_sample(0, 99).model_copy(update={"request_rate_per_second": 6.0}),
        ]
    )
    group = build_model_groups(benchmark, records, samples)[0]
    initial, resumed = group.resource_correlations
    assert initial.execution_segment_id == "initial"
    assert initial.metrics[0].client_duration_ns.coefficient == pytest.approx(1)
    assert resumed.execution_segment_id == "resume-2"
    assert resumed.metrics[0].client_duration_ns.coefficient == pytest.approx(-1)
    assert resumed.metrics[0].ttft_ns.paired_count == 1
    assert resumed.metrics[0].ttft_ns.coefficient is None
    assert len(resumed.metrics) == 3
    gpu0, vram0, gpu1, vram1 = initial.metrics[3:]
    assert (gpu0.device_id, gpu1.device_id) == ("0", "1")
    assert gpu0.client_duration_ns.coefficient == pytest.approx(1)
    assert vram0.client_duration_ns.coefficient == pytest.approx(-1)
    assert gpu1.client_duration_ns.coefficient == pytest.approx(-1)
    assert vram1.client_duration_ns.coefficient == pytest.approx(1)
    assert gpu1.client_duration_ns.coverage == 2 / 3


def test_periods_and_missing_resource_windows_do_not_create_pairs() -> None:
    records = [timed_trial(i) for i in (1, 2)]
    for record, period in zip(records, ("base", "burst"), strict=True):
        record.traffic_period = record.measurement.traffic_period = TrafficPeriod(
            period=period, cycle_index=0, original_offset_ns=record.scheduled_offset_ns
        )
    group = build_model_groups(make_benchmark(rate=5), records, [timed_sample(1, 25)])[
        0
    ]
    base, burst = group.resource_correlations
    assert [base.traffic_period, burst.traffic_period] == ["base", "burst"]
    assert base.metrics[0].client_duration_ns.coverage == 0
    assert base.metrics[0].client_duration_ns.coefficient is None
    assert burst.metrics[0].client_duration_ns.paired_count == 1
    assert burst.metrics[0].client_duration_ns.coefficient is None


def test_concurrent_trials_share_readings_and_zero_correlation_is_valid() -> None:
    trials = [timed_trial(i) for i in (1, 2, 3)]
    trials[0].finished_at += timedelta(seconds=1)
    samples = [timed_sample(0, 0), timed_sample(1, 40), timed_sample(2, 20)]
    # Overlapping trial means are 20, 40, 20: nonconstant but uncorrelated
    # with increasing latency. The shared reading is not consumed or duplicated.
    group = build_model_groups(make_benchmark(rate=5), trials, samples)[0]
    estimate = group.resource_correlations[0].metrics[0].client_duration_ns
    assert estimate.paired_count == 3
    assert estimate.coverage == 1
    assert estimate.coefficient == pytest.approx(0)
