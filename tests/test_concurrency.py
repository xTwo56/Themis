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
    ErrorInformation,
    ModelMeasurement,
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


class CoordinatedClient:
    def __init__(self, warmup_runs: int, concurrency: int) -> None:
        self.warmup_runs = warmup_runs
        self.concurrency = concurrency
        self.lock = Lock()
        self.release = Event()
        self.release_first = Event()
        self.prompt_calls: dict[str, int] = {}
        self.active = 0
        self.maximum_active = 0
        self.active_models: set[str] = set()
        self.models_overlapped = False
        self.completions: list[tuple[str, str]] = []

    def post(
        self,
        url: str,
        *,
        json: dict[str, Any],
        timeout: float,
    ) -> StubResponse:
        del url, timeout
        if "prompt" not in json:
            return StubResponse("")

        model = json["model"]
        prompt = json["prompt"]
        with self.lock:
            call_number = self.prompt_calls.get(model, 0) + 1
            self.prompt_calls[model] = call_number
        if call_number <= self.warmup_runs:
            return StubResponse()

        with self.lock:
            if self.active_models and model not in self.active_models:
                self.models_overlapped = True
            self.active_models.add(model)
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
            if self.active == self.concurrency:
                self.release.set()

        assert self.release.wait(timeout=1)
        if self.concurrency > 1 and prompt.endswith("First"):
            assert self.release_first.wait(timeout=1)
        else:
            self.release_first.set()

        with self.lock:
            self.completions.append((model, prompt))
            self.active -= 1
            if self.active == 0:
                self.active_models.remove(model)
        return StubResponse()


def make_benchmark(*, concurrency: int = 2) -> BenchmarkSpec:
    return BenchmarkSpec.model_validate(
        {
            "name": "concurrency-test",
            "models": ["model-a", "model-b"],
            "prompt_template": "Classify: {input}",
            "generation": {
                "temperature": 0.0,
                "max_output_tokens": 8,
                "context_length": 4096,
            },
            "execution": {
                "warmup_runs": 1,
                "repetitions": 1,
                "mode": "warm",
                "client_concurrency": concurrency,
            },
            "dataset": "/tmp/cases.jsonl",
            "scorer": "classification",
        }
    )


def make_cases() -> list[BenchmarkCase]:
    return [
        BenchmarkCase(id="one", input="First", expected="yes"),
        BenchmarkCase(id="two", input="Second", expected="yes"),
        BenchmarkCase(id="three", input="Third", expected="yes"),
    ]


class SweepClient:
    def __init__(self) -> None:
        self.lock = Lock()
        self.events: list[tuple[str, str]] = []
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
        with self.lock:
            if "prompt" not in json:
                self.events.append((model, "unload"))
                self.needs_warmup[model] = True
                return StubResponse("")
            if self.needs_warmup.get(model, False):
                self.events.append((model, "warmup"))
                self.needs_warmup[model] = False
            else:
                self.events.append((model, json["prompt"]))
        return StubResponse()


def make_sweep_benchmark() -> BenchmarkSpec:
    document = make_benchmark().model_dump()
    document["execution"].pop("client_concurrency")
    document["execution"]["client_concurrency_levels"] = [1, 2]
    return BenchmarkSpec.model_validate(document)


def test_concurrent_warm_execution_is_bounded_ordered_and_model_isolated() -> None:
    benchmark = make_benchmark()
    client = CoordinatedClient(benchmark.execution.warmup_runs, 2)
    records: list[TrialRecord] = []

    measurements = execute_benchmark(
        OllamaBackend(benchmark, client),
        benchmark,
        make_cases(),
        record_trial=records.append,
    )

    assert client.maximum_active == 2
    assert client.models_overlapped is False
    assert client.completions.index(("model-a", "Classify: Second")) < (
        client.completions.index(("model-a", "Classify: First"))
    )
    assert [measurement.sequence_index for measurement in measurements] == list(
        range(1, 7)
    )
    assert records[0].sequence_index == 2
    assert sorted(record.sequence_index for record in records) == list(range(1, 7))
    assert [measurement.model_name for measurement in measurements] == [
        "model-a",
        "model-a",
        "model-a",
        "model-b",
        "model-b",
        "model-b",
    ]


def test_concurrency_one_preserves_submission_and_completion_order() -> None:
    benchmark = make_benchmark(concurrency=1)
    client = CoordinatedClient(benchmark.execution.warmup_runs, 1)

    measurements = execute_benchmark(
        OllamaBackend(benchmark, client), benchmark, make_cases()
    )

    assert [measurement.sequence_index for measurement in measurements] == list(
        range(1, 7)
    )
    assert client.completions == [
        ("model-a", "Classify: First"),
        ("model-a", "Classify: Second"),
        ("model-a", "Classify: Third"),
        ("model-b", "Classify: First"),
        ("model-b", "Classify: Second"),
        ("model-b", "Classify: Third"),
    ]


def test_concurrent_trials_are_durable_jsonl_in_sequence_order(tmp_path: Path) -> None:
    benchmark = make_benchmark()
    cases = make_cases()
    store = RunPersistence.create(
        tmp_path,
        benchmark,
        cases,
        "test-version",
        run_id="concurrent-run",
    )
    client = CoordinatedClient(benchmark.execution.warmup_runs, 2)

    execute_benchmark(
        OllamaBackend(benchmark, client),
        benchmark,
        cases,
        record_trial=store.append_trial,
    )
    records = load_trial_records(store.trials_path)

    assert len(store.trials_path.read_text(encoding="utf-8").splitlines()) == 6
    assert records[0].sequence_index == 2
    assert sorted(record.sequence_index for record in records) == list(range(1, 7))
    assert all(record.measurement is not None for record in records)
    assert sorted(record.measurement.sequence_index for record in records) == list(
        range(1, 7)
    )
    loaded_manifest = RunManifest.model_validate_json(
        store.manifest_path.read_text(encoding="utf-8")
    )
    assert loaded_manifest.benchmark_spec.execution.client_concurrency == 2


def test_wall_throughput_and_shuffled_report_are_deterministic(tmp_path: Path) -> None:
    benchmark = make_benchmark()
    cases = make_cases()
    store = RunPersistence.create(
        tmp_path,
        benchmark,
        cases,
        "test-version",
        run_id="report-run",
    )
    started_at = datetime(2026, 12, 13, 8, 0, tzinfo=UTC)
    measurements: list[ModelMeasurement] = []
    records: list[TrialRecord] = []
    for sequence_index in range(1, 4):
        measurement = ModelMeasurement(
            model_name="model-a",
            case_id=f"case-{sequence_index}",
            repetition=1,
            sequence_index=sequence_index,
            response_text="yes",
            is_correct=True,
            client_duration_ns=100,
            ollama_duration_ns=90,
            load_duration_ns=1,
            prompt_token_count=1,
            prompt_duration_ns=1,
            output_token_count=1,
            output_duration_ns=1,
            raw_response={"response": "yes"},
        )
        measurements.append(measurement)
        records.append(
            TrialRecord(
                schema_version="1.0",
                model_name="model-a",
                case_id=measurement.case_id,
                repetition=1,
                sequence_index=sequence_index,
                execution_mode="warm",
                started_at=started_at,
                finished_at=started_at + timedelta(seconds=2),
                status="succeeded",
                measurement=measurement,
            )
        )

    performance = aggregate_performance(measurements, {"model-a": 2_000_000_000})[0]
    generated_at = datetime(2026, 12, 13, 9, 0, tzinfo=UTC)
    forward = build_benchmark_report(store.manifest, records, generated_at=generated_at)
    reverse = build_benchmark_report(
        store.manifest, list(reversed(records)), generated_at=generated_at
    )

    assert performance.measured_wall_duration_ns == 2_000_000_000
    assert performance.completed_trials_per_second == 1.5
    assert forward == reverse
    assert forward.groups[0].measured_wall_duration_ns == 2_000_000_000
    assert forward.groups[0].completed_trials_per_second == 1.5
    assert forward.groups[0].client_concurrency == 2
    loaded_report = BenchmarkReport.model_validate_json(forward.model_dump_json())
    assert loaded_report.groups[0].client_concurrency == 2

    result = BenchmarkResult(
        schema_version="1.0",
        started_at=generated_at,
        ended_at=generated_at,
        benchmark_spec=benchmark,
        cases=cases,
        measurements=measurements,
        quality_summaries=[],
        performance_summaries=[performance],
    )
    loaded_result = BenchmarkResult.model_validate_json(result.model_dump_json())
    assert loaded_result.benchmark_spec.execution.client_concurrency == 2
    assert loaded_result.measurements[0].sequence_index == 1
    assert loaded_result.performance_summaries[0].completed_trials_per_second == 1.5


def test_sweep_runs_each_model_and_level_with_separate_lifecycle() -> None:
    benchmark = make_sweep_benchmark()
    client = SweepClient()
    wall_durations: dict[tuple[str, int], int] = {}
    records: list[TrialRecord] = []

    measurements = execute_benchmark(
        OllamaBackend(benchmark, client),
        benchmark,
        make_cases(),
        record_trial=records.append,
        model_wall_durations_ns=wall_durations,
    )

    assert [(item.model_name, item.client_concurrency) for item in measurements] == [
        ("model-a", 1),
        ("model-a", 1),
        ("model-a", 1),
        ("model-a", 2),
        ("model-a", 2),
        ("model-a", 2),
        ("model-b", 1),
        ("model-b", 1),
        ("model-b", 1),
        ("model-b", 2),
        ("model-b", 2),
        ("model-b", 2),
    ]
    assert [item.sequence_index for item in measurements] == list(range(1, 13))
    assert sorted(record.sequence_index for record in records) == list(range(1, 13))
    assert all(
        record.client_concurrency == record.measurement.client_concurrency
        for record in records
        if record.measurement is not None
    )
    assert set(wall_durations) == {
        ("model-a", 1),
        ("model-a", 2),
        ("model-b", 1),
        ("model-b", 2),
    }
    assert client.events.count(("model-a", "unload")) == 4
    assert client.events.count(("model-b", "unload")) == 4
    assert client.events.count(("model-a", "warmup")) == 2
    assert client.events.count(("model-b", "warmup")) == 2
    assert [event for model, event in client.events if model == "model-a"] == [
        "unload",
        "warmup",
        "Classify: First",
        "Classify: Second",
        "Classify: Third",
        "unload",
        "unload",
        "warmup",
        "Classify: First",
        "Classify: Second",
        "Classify: Third",
        "unload",
    ]
    first_model_b_event = next(
        index for index, (model, _) in enumerate(client.events) if model == "model-b"
    )
    assert all(model == "model-a" for model, _ in client.events[:first_model_b_event])


def test_sweep_summaries_reports_and_round_trips_are_per_level(tmp_path: Path) -> None:
    benchmark = make_sweep_benchmark()
    cases = make_cases()
    client = SweepClient()
    records: list[TrialRecord] = []
    wall_durations: dict[tuple[str, int], int] = {}
    measurements = execute_benchmark(
        OllamaBackend(benchmark, client),
        benchmark,
        cases,
        record_trial=records.append,
        model_wall_durations_ns=wall_durations,
    )
    records.append(
        TrialRecord(
            schema_version="1.0",
            model_name="model-b",
            case_id="failed-case",
            repetition=1,
            sequence_index=13,
            client_concurrency=2,
            execution_mode="warm",
            started_at=datetime(2026, 12, 13, 8, 0, tzinfo=UTC),
            finished_at=datetime(2026, 12, 13, 8, 0, 1, tzinfo=UTC),
            status="failed",
            error=ErrorInformation(error_type="RuntimeError", message="failed"),
        )
    )
    quality = aggregate_quality(measurements)
    performance = aggregate_performance(measurements, wall_durations)
    store = RunPersistence.create(
        tmp_path,
        benchmark,
        cases,
        "test-version",
        run_id="sweep-run",
    )
    report = build_benchmark_report(store.manifest, records)

    expected_keys = [
        ("model-a", 1),
        ("model-a", 2),
        ("model-b", 1),
        ("model-b", 2),
    ]
    assert [(item.model_name, item.client_concurrency) for item in quality] == (
        expected_keys
    )
    assert [(item.model_name, item.client_concurrency) for item in performance] == (
        expected_keys
    )
    assert [(item.model_name, item.client_concurrency) for item in report.groups] == (
        expected_keys
    )
    assert all(item.measured_run_count == 3 for item in performance)
    assert all(item.completed_trials_per_second is not None for item in performance)
    assert [item.total_trial_count for item in report.groups] == [3, 3, 3, 4]
    assert [item.failure_rate for item in report.groups] == [0.0, 0.0, 0.0, 0.25]

    result = BenchmarkResult(
        schema_version="1.0",
        started_at=datetime(2026, 12, 13, 8, 0, tzinfo=UTC),
        ended_at=datetime(2026, 12, 13, 8, 1, tzinfo=UTC),
        benchmark_spec=benchmark,
        cases=cases,
        measurements=measurements,
        quality_summaries=quality,
        performance_summaries=performance,
    )
    loaded_result = BenchmarkResult.model_validate_json(result.model_dump_json())
    loaded_manifest = RunManifest.model_validate_json(store.manifest.model_dump_json())
    loaded_report = BenchmarkReport.model_validate_json(report.model_dump_json())

    assert loaded_result.benchmark_spec.execution.client_concurrency_levels == [1, 2]
    assert loaded_manifest.benchmark_spec.execution.client_concurrency_levels == [1, 2]
    assert [group.client_concurrency for group in loaded_report.groups] == [1, 2, 1, 2]
