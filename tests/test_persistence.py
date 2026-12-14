from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from themis import persistence
from themis.config import BenchmarkCase, BenchmarkSpec, load_benchmark
from themis.ollama import OllamaBackend
from themis.persistence import (
    RunPersistence,
    load_run_manifest,
    load_trial_records,
    run_persisted_benchmark,
)
from themis.runner import (
    BenchmarkResult,
    ErrorInformation,
    ModelMeasurement,
    TrialRecord,
)


class StubResponse:
    def __init__(
        self,
        result: dict[str, Any],
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error = error

    def raise_for_status(self) -> None:
        if self.error is not None:
            raise self.error

    def json(self) -> dict[str, Any]:
        return self.result


class StubClient:
    def __init__(self, errors: dict[int, Exception] | None = None) -> None:
        self.errors = errors or {}
        self.requests: list[dict[str, Any]] = []

    def post(
        self,
        url: str,
        *,
        json: dict[str, Any],
        timeout: float,
    ) -> StubResponse:
        self.requests.append({"url": url, "json": json, "timeout": timeout})
        call_number = len(self.requests)
        result = make_raw_response("yes") if "prompt" in json else {}
        return StubResponse(result, self.errors.get(call_number))


def make_raw_response(response_text: str) -> dict[str, Any]:
    return {
        "response": response_text,
        "total_duration": 20,
        "load_duration": 1,
        "prompt_eval_count": 3,
        "prompt_eval_duration": 10,
        "eval_count": 2,
        "eval_duration": 5,
    }


def make_benchmark(*, mode: str = "cold") -> BenchmarkSpec:
    return BenchmarkSpec.model_validate(
        {
            "name": "persistence-test",
            "models": ["model-a", "model-b"],
            "prompt_template": "Classify: {input}",
            "generation": {
                "temperature": 0.0,
                "max_output_tokens": 8,
                "context_length": 4096,
            },
            "execution": {
                "warmup_runs": 0 if mode == "cold" else 1,
                "repetitions": 1,
                "mode": mode,
            },
            "dataset": "/tmp/cases.jsonl",
            "scorer": "classification",
        }
    )


def make_cases() -> list[BenchmarkCase]:
    return [
        BenchmarkCase(id="case-one", input="First", expected="yes"),
        BenchmarkCase(id="case-two", input="Second", expected="yes"),
    ]


def make_measurement() -> ModelMeasurement:
    return ModelMeasurement(
        model_name="model-a",
        case_id="case-one",
        repetition=1,
        response_text="yes",
        is_correct=True,
        client_duration_ns=30,
        ollama_duration_ns=20,
        load_duration_ns=1,
        prompt_token_count=3,
        prompt_duration_ns=10,
        output_token_count=2,
        output_duration_ns=5,
        raw_response=make_raw_response("yes"),
    )


def make_trial_record(*, status: str = "succeeded") -> TrialRecord:
    timestamp = datetime(2026, 12, 9, 8, 0, tzinfo=UTC)
    values: dict[str, Any] = {
        "schema_version": "1.0",
        "model_name": "model-a",
        "case_id": "case-one",
        "repetition": 1,
        "execution_mode": "cold",
        "started_at": timestamp,
        "finished_at": timestamp,
        "status": status,
    }
    if status == "succeeded":
        values["measurement"] = make_measurement()
    else:
        values["error"] = ErrorInformation(
            error_type="RuntimeError",
            message="request failed",
        )
    return TrialRecord.model_validate(values)


def write_benchmark_files(tmp_path: Path, *, mode: str = "cold") -> Path:
    dataset_path = tmp_path / "cases.jsonl"
    dataset_path.write_text(
        '{"id":"case-one","input":"First","expected":"yes"}\n'
        '{"id":"case-two","input":"Second","expected":"yes"}',
        encoding="utf-8",
    )
    benchmark_path = tmp_path / "benchmark.yaml"
    benchmark = make_benchmark(mode=mode).model_dump(mode="json")
    benchmark["dataset"] = dataset_path.name
    benchmark_path.write_text(yaml.safe_dump(benchmark), encoding="utf-8")
    return benchmark_path


def test_run_directories_are_unique(tmp_path: Path) -> None:
    started_at = datetime(2026, 12, 9, 8, 0, tzinfo=UTC)

    first = RunPersistence.create(
        tmp_path,
        make_benchmark(),
        make_cases(),
        "0.12.0",
        started_at=started_at,
    )
    second = RunPersistence.create(
        tmp_path,
        make_benchmark(),
        make_cases(),
        "0.12.0",
        started_at=started_at,
    )

    assert first.run_directory != second.run_directory
    assert first.run_directory.parent == tmp_path
    assert second.run_directory.parent == tmp_path


def test_run_directory_refuses_overwrite(tmp_path: Path) -> None:
    RunPersistence.create(
        tmp_path,
        make_benchmark(),
        make_cases(),
        "0.12.0",
        run_id="fixed-run",
    )

    with pytest.raises(FileExistsError):
        RunPersistence.create(
            tmp_path,
            make_benchmark(),
            make_cases(),
            "0.12.0",
            run_id="fixed-run",
        )


def test_initial_manifest_is_running_and_complete(tmp_path: Path) -> None:
    store = RunPersistence.create(
        tmp_path,
        make_benchmark(),
        make_cases(),
        "0.12.0",
        run_id="initial-run",
    )

    manifest = load_run_manifest(store.manifest_path)

    assert manifest.status == "running"
    assert manifest.finished_at is None
    assert manifest.terminal_error is None
    assert manifest.benchmark_spec == make_benchmark()
    assert manifest.dataset.root == make_cases()
    assert manifest.python_version
    assert manifest.operating_system
    assert manifest.platform_information
    assert manifest.ollama_version == "0.12.0"
    assert store.trials_path.read_text(encoding="utf-8") == ""
    assert not store.result_path.exists()


def test_trial_record_validates_success_and_failure() -> None:
    successful = make_trial_record()
    failed = make_trial_record(status="failed")

    assert successful.measurement == make_measurement()
    assert successful.error is None
    assert failed.measurement is None
    assert failed.error is not None
    assert failed.error.error_type == "RuntimeError"


@pytest.mark.parametrize(
    ("status", "measurement", "error"),
    [
        ("succeeded", None, None),
        (
            "succeeded",
            make_measurement(),
            ErrorInformation(error_type="E", message="x"),
        ),
        ("failed", make_measurement(), None),
        ("failed", None, None),
    ],
)
def test_trial_record_rejects_invalid_outcome_combinations(
    status: str,
    measurement: ModelMeasurement | None,
    error: ErrorInformation | None,
) -> None:
    timestamp = datetime(2026, 12, 9, 8, 0, tzinfo=UTC)

    with pytest.raises(ValidationError):
        TrialRecord.model_validate(
            {
                "schema_version": "1.0",
                "model_name": "model-a",
                "case_id": "case-one",
                "repetition": 1,
                "execution_mode": "cold",
                "started_at": timestamp,
                "finished_at": timestamp,
                "status": status,
                "measurement": measurement,
                "error": error,
            }
        )


def test_trial_append_and_loading_preserve_order_and_fields(tmp_path: Path) -> None:
    store = RunPersistence.create(
        tmp_path,
        make_benchmark(),
        make_cases(),
        "0.12.0",
    )
    successful = make_trial_record()
    failed = make_trial_record(status="failed")

    store.append_trial(successful)
    store.append_trial(failed)
    records = load_trial_records(store.trials_path)

    assert records == [successful, failed]
    assert len(store.trials_path.read_text(encoding="utf-8").splitlines()) == 2
    assert records[0].execution_mode == "cold"
    assert records[0].measurement == make_measurement()


def test_atomic_manifest_and_result_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replacements: list[Path] = []
    real_replace = persistence.os.replace

    def record_replace(source: Path, destination: Path) -> None:
        replacements.append(Path(destination))
        real_replace(source, destination)

    monkeypatch.setattr(persistence.os, "replace", record_replace)
    timestamp = datetime(2026, 12, 9, 8, 0, tzinfo=UTC)
    store = RunPersistence.create(
        tmp_path,
        make_benchmark(),
        make_cases(),
        "0.12.0",
        started_at=timestamp,
    )
    result = BenchmarkResult(
        schema_version="1.0",
        started_at=timestamp,
        ended_at=timestamp,
        benchmark_spec=make_benchmark(),
        cases=make_cases(),
        measurements=[],
        quality_summaries=[],
        performance_summaries=[],
    )

    store.write_result(result)
    store.mark_completed(timestamp)

    assert replacements.count(store.manifest_path) == 2
    assert replacements.count(store.result_path) == 1
    assert not list(store.run_directory.glob("*.tmp"))


def test_successful_persisted_run_writes_trials_result_and_manifest(
    tmp_path: Path,
) -> None:
    benchmark_path = write_benchmark_files(tmp_path, mode="warm")
    output_root = tmp_path / "results"
    client = StubClient()
    benchmark = load_benchmark(benchmark_path)

    result, run_directory = run_persisted_benchmark(
        OllamaBackend(benchmark, client),
        benchmark_path,
        "0.12.0",
        output_root,
    )
    manifest = load_run_manifest(run_directory / "manifest.json")
    records = load_trial_records(run_directory / "trials.jsonl")
    stored_result = BenchmarkResult.model_validate_json(
        (run_directory / "result.json").read_text(encoding="utf-8")
    )

    assert manifest.status == "completed"
    assert manifest.finished_at is not None
    assert manifest.terminal_error is None
    assert stored_result == result
    assert len(records) == 4
    assert len((run_directory / "trials.jsonl").read_text().splitlines()) == 4
    assert len(client.requests) == 10
    assert all(record.status == "succeeded" for record in records)
    assert all(record.execution_mode == "warm" for record in records)
    assert [
        (record.model_name, record.case_id, record.repetition) for record in records
    ] == [
        ("model-a", "case-one", 1),
        ("model-a", "case-two", 1),
        ("model-b", "case-one", 1),
        ("model-b", "case-two", 1),
    ]
    assert len(records) == len(result.measurements)


def test_completed_trials_survive_later_failure(tmp_path: Path) -> None:
    benchmark_path = write_benchmark_files(tmp_path)
    output_root = tmp_path / "results"
    inference_error = RuntimeError("inference failed")
    client = StubClient(errors={3: inference_error})
    benchmark = load_benchmark(benchmark_path)

    with pytest.raises(RuntimeError) as raised:
        run_persisted_benchmark(
            OllamaBackend(benchmark, client),
            benchmark_path,
            "0.12.0",
            output_root,
        )

    run_directory = next(output_root.iterdir())
    manifest = load_run_manifest(run_directory / "manifest.json")
    records = load_trial_records(run_directory / "trials.jsonl")

    assert raised.value is inference_error
    assert manifest.status == "failed"
    assert manifest.finished_at is not None
    assert manifest.terminal_error == ErrorInformation(
        error_type="RuntimeError",
        message="inference failed",
    )
    assert [record.status for record in records] == ["succeeded", "failed"]
    assert records[0].case_id == "case-one"
    assert records[1].case_id == "case-two"
    assert records[1].error == manifest.terminal_error
    assert not (run_directory / "result.json").exists()


def test_manifest_and_trials_load_without_ollama(tmp_path: Path) -> None:
    store = RunPersistence.create(
        tmp_path,
        make_benchmark(),
        make_cases(),
        "offline-version",
    )
    record = make_trial_record()
    store.append_trial(record)

    assert load_run_manifest(store.manifest_path).ollama_version == "offline-version"
    assert load_trial_records(store.trials_path) == [record]


def test_malformed_jsonl_reports_line_number(tmp_path: Path) -> None:
    trials_path = tmp_path / "trials.jsonl"
    trials_path.write_text(
        make_trial_record().model_dump_json() + "\n{" + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="line 2"):
        load_trial_records(trials_path)


def test_jsonl_loader_rejects_unknown_fields(tmp_path: Path) -> None:
    trials_path = tmp_path / "trials.jsonl"
    document = make_trial_record().model_dump_json()
    trials_path.write_text(
        document[:-1] + ',"unknown":true}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="line 1"):
        load_trial_records(trials_path)
