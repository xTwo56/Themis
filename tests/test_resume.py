from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from themis import cli
from themis.backend import (
    BackendCapabilities,
    BackendIdentity,
    GenerationRequest,
    GenerationResponse,
)
from themis.config import BenchmarkCase, BenchmarkSpec
from themis.persistence import (
    ResumeLock,
    RunPersistence,
    load_run_manifest,
    load_trial_records,
    resume_persisted_benchmark,
    validate_resume_artifacts,
)
from themis.reporting import generate_stored_run_report
from themis.runner import ErrorInformation, ModelMeasurement, TrialRecord


class BackendDouble:
    def __init__(self, interrupt_on_generate: int | None = None) -> None:
        self.interrupt_on_generate = interrupt_on_generate
        self.generate_calls = 0
        self.events: list[str] = []

    @property
    def identity(self) -> BackendIdentity:
        return BackendIdentity(name="ollama", version="test")

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            buffered_generation=True,
            streaming_generation=False,
            warm_up=True,
            unload=True,
            cold_requests=True,
            resident_requests=True,
        )

    def health_check(self) -> BackendIdentity:
        return self.identity

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.generate_calls += 1
        self.events.append(f"generate:{request.model_name}")
        if self.generate_calls == self.interrupt_on_generate:
            raise KeyboardInterrupt("interrupted")
        return GenerationResponse(text="yes", raw_response={})

    def generate_stream(self, request: GenerationRequest):
        raise NotImplementedError

    def warm_up(self, request: GenerationRequest) -> None:
        self.events.append(f"warm:{request.model_name}")

    def unload(self, model_name: str) -> None:
        self.events.append(f"unload:{model_name}")


def make_store(tmp_path: Path, *, mode: str = "warm") -> RunPersistence:
    tmp_path.mkdir(parents=True, exist_ok=True)
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text('{"id":"case","input":"question","expected":"yes"}\n')
    benchmark = BenchmarkSpec.model_validate(
        {
            "name": "resume-test",
            "models": ["model-a", "model-b"],
            "prompt_template": "Answer: {input}",
            "generation": {
                "temperature": 0.0,
                "max_output_tokens": 8,
                "context_length": 1024,
            },
            "execution": {
                "warmup_runs": 1 if mode == "warm" else 0,
                "repetitions": 2,
                "mode": mode,
            },
            "dataset": str(dataset),
            "scorer": "classification",
        }
    )
    return RunPersistence.create(
        tmp_path,
        benchmark,
        [BenchmarkCase(id="case", input="question", expected="yes")],
        "test",
        run_id="resume-run",
    )


def first_record(segment: str = "initial") -> TrialRecord:
    started = datetime.now(UTC)
    measurement = ModelMeasurement(
        model_name="model-a",
        case_id="case",
        repetition=1,
        sequence_index=1,
        execution_segment_id=segment,
        client_concurrency=1,
        response_text="yes",
        is_correct=True,
        score=1.0,
        client_duration_ns=10,
        raw_response={},
    )
    return TrialRecord(
        schema_version="1.0",
        model_name="model-a",
        case_id="case",
        repetition=1,
        sequence_index=1,
        execution_segment_id=segment,
        client_concurrency=1,
        execution_mode="warm",
        started_at=started,
        finished_at=started + timedelta(microseconds=1),
        status="succeeded",
        measurement=measurement,
    )


def interrupt_store(store: RunPersistence) -> None:
    store.append_trial(first_record())
    store.mark_interrupted(KeyboardInterrupt("stopped"))


def test_resume_executes_only_missing_trials_and_rewarms_each_phase(
    tmp_path: Path,
) -> None:
    store = make_store(tmp_path)
    interrupt_store(store)
    backend = BackendDouble()

    result = resume_persisted_benchmark(backend, store.run_directory)

    records = load_trial_records(store.trials_path)
    assert [record.sequence_index for record in records] == [1, 2, 3, 4]
    assert [record.execution_segment_id for record in records] == [
        "initial",
        "resume-2",
        "resume-2",
        "resume-2",
    ]
    assert backend.generate_calls == 3
    assert backend.events == [
        "unload:model-a",
        "warm:model-a",
        "generate:model-a",
        "unload:model-a",
        "unload:model-b",
        "warm:model-b",
        "generate:model-b",
        "generate:model-b",
        "unload:model-b",
    ]
    manifest = load_run_manifest(store.manifest_path)
    assert manifest.status == "completed"
    assert [segment.status for segment in manifest.execution_segments] == [
        "interrupted",
        "completed",
    ]
    assert len(result.measurements) == 4
    assert store.result_path.is_file()


def test_repeated_interruption_remains_resumable(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    interrupt_store(store)

    with pytest.raises(KeyboardInterrupt):
        resume_persisted_benchmark(
            BackendDouble(interrupt_on_generate=2), store.run_directory
        )

    interrupted = load_run_manifest(store.manifest_path)
    assert interrupted.status == "interrupted"
    assert [
        record.sequence_index for record in load_trial_records(store.trials_path)
    ] == [
        1,
        2,
    ]

    result = resume_persisted_benchmark(BackendDouble(), store.run_directory)

    assert [measurement.sequence_index for measurement in result.measurements] == [
        1,
        2,
        3,
        4,
    ]
    assert [
        segment.status
        for segment in load_run_manifest(store.manifest_path).execution_segments
    ] == ["interrupted", "interrupted", "completed"]


def test_resume_treats_persisted_failures_as_completed(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    started = datetime.now(UTC)
    store.append_trial(
        TrialRecord(
            schema_version="1.0",
            model_name="model-a",
            case_id="case",
            repetition=1,
            sequence_index=1,
            execution_segment_id="initial",
            client_concurrency=1,
            execution_mode="warm",
            started_at=started,
            finished_at=started + timedelta(microseconds=1),
            status="failed",
            error=ErrorInformation(error_type="RuntimeError", message="failed"),
        )
    )
    store.mark_interrupted(KeyboardInterrupt("stopped"))
    backend = BackendDouble()

    result = resume_persisted_benchmark(backend, store.run_directory)

    assert backend.generate_calls == 3
    assert [
        record.sequence_index for record in load_trial_records(store.trials_path)
    ] == [
        1,
        2,
        3,
        4,
    ]
    assert len(result.measurements) == 3
    model_a = next(
        summary
        for summary in result.performance_summaries
        if summary.model_name == "model-a"
    )
    assert model_a.measured_run_count == 2
    assert model_a.failed_run_count == 1
    assert model_a.failure_rate == 0.5
    assert model_a.observation_counts["client_duration_ns"].missing_count == 1


def test_resume_rejects_completed_backend_mismatch_and_lock(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    store.mark_completed()
    with pytest.raises(ValueError, match="not resumable"):
        resume_persisted_benchmark(BackendDouble(), store.run_directory)

    other = make_store(tmp_path / "other")
    interrupt_store(other)
    with (
        ResumeLock(other.run_directory),
        pytest.raises(RuntimeError, match="holds the run lock"),
    ):
        resume_persisted_benchmark(BackendDouble(), other.run_directory)

    class WrongBackend(BackendDouble):
        @property
        def identity(self) -> BackendIdentity:
            return BackendIdentity(name="openai_compatible")

    with pytest.raises(ValueError, match="backend is incompatible"):
        resume_persisted_benchmark(WrongBackend(), other.run_directory)


def test_resume_validation_rejects_duplicate_conflicting_and_unknown_trials(
    tmp_path: Path,
) -> None:
    store = make_store(tmp_path)
    interrupt_store(store)
    manifest = load_run_manifest(store.manifest_path)
    records = load_trial_records(store.trials_path)

    with pytest.raises(ValueError, match="duplicate trial identity"):
        validate_resume_artifacts(manifest, [*records, records[0]], [])

    conflicting = records[0].model_copy(update={"case_id": "unknown"})
    with pytest.raises(ValueError, match="conflicting trial identity"):
        validate_resume_artifacts(manifest, [conflicting], [])

    unknown = records[0].model_copy(update={"sequence_index": 99})
    with pytest.raises(ValueError, match="unknown trial identity"):
        validate_resume_artifacts(manifest, [unknown], [])


def test_resume_validates_dataset_fingerprint(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    interrupt_store(store)
    Path(store.manifest.benchmark_spec.dataset).write_text(
        '{"id":"case","input":"changed","expected":"yes"}\n'
    )

    with pytest.raises(ValueError, match="fingerprint has changed"):
        resume_persisted_benchmark(BackendDouble(), store.run_directory)


def test_segmented_report_excludes_interruption_downtime(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    interrupt_store(store)
    resume_persisted_benchmark(BackendDouble(), store.run_directory)

    report = generate_stored_run_report(store.run_directory)
    model_a = report.groups[0]

    assert model_a.total_trial_count == 2
    assert model_a.measured_wall_duration_ns is not None
    assert model_a.measured_wall_duration_ns < 1_000_000_000


def test_resume_cli_completes_and_regenerates_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store = make_store(tmp_path)
    interrupt_store(store)
    backend = BackendDouble()
    monkeypatch.setattr(
        cli, "create_ollama_client", lambda benchmark: nullcontext(None)
    )
    monkeypatch.setattr(cli, "OllamaBackend", lambda benchmark, client: backend)

    exit_code = cli.main(["resume", str(store.run_directory)])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out.strip() == str(store.run_directory)
    assert (store.run_directory / "result.json").is_file()
    assert (store.run_directory / "report.json").is_file()
