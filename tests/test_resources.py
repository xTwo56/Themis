from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from typing import Any

import pytest

from themis.config import BenchmarkCase, BenchmarkSpec
from themis.ollama import OllamaBackend
from themis.persistence import (
    RunPersistence,
    load_resource_samples,
)
from themis.reporting import BenchmarkReport, generate_stored_run_report
from themis.resources import ResourceSample, ResourceSampler, aggregate_resources
from themis.runner import BenchmarkResult, execute_benchmark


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
