import os
import platform
import secrets
import tempfile
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Literal

from pydantic import Field, ValidationError, field_validator, model_validator

from themis.backend import InferenceBackend
from themis.config import (
    BenchmarkCase,
    BenchmarkDataset,
    BenchmarkSpec,
    StrictModel,
    load_benchmark,
    load_dataset,
)
from themis.resources import ResourceSample, aggregate_resources
from themis.runner import (
    BenchmarkResult,
    ErrorInformation,
    TrialRecord,
    aggregate_performance,
    aggregate_quality,
    execute_benchmark,
)


class RunManifest(StrictModel):
    schema_version: Literal["1.0"]
    run_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    status: Literal["running", "completed", "failed"]
    started_at: datetime
    finished_at: datetime | None = None
    benchmark_spec: BenchmarkSpec
    dataset: BenchmarkDataset
    python_version: str = Field(min_length=1)
    operating_system: str = Field(min_length=1)
    platform_information: str = Field(min_length=1)
    ollama_version: str = Field(min_length=1)
    terminal_error: ErrorInformation | None = None

    @field_validator("started_at", "finished_at")
    @classmethod
    def timestamps_are_utc(cls, value: datetime | None) -> datetime | None:
        if value is not None and (
            value.tzinfo is None or value.utcoffset() != timedelta(0)
        ):
            raise ValueError("manifest timestamps must be timezone-aware UTC")
        return value

    @model_validator(mode="after")
    def state_is_consistent(self) -> "RunManifest":
        if self.finished_at is not None and self.finished_at < self.started_at:
            raise ValueError("manifest finish timestamp cannot precede start timestamp")
        if self.status == "running":
            if self.finished_at is not None or self.terminal_error is not None:
                raise ValueError("running manifest cannot be finished")
        elif self.status == "completed":
            if self.finished_at is None or self.terminal_error is not None:
                raise ValueError("completed manifest requires only a finish time")
        elif self.finished_at is None or self.terminal_error is None:
            raise ValueError("failed manifest requires finish time and error")
        return self


def generate_run_id(now: datetime | None = None) -> str:
    timestamp = now or datetime.now(UTC)
    return f"{timestamp.astimezone(UTC):%Y%m%dT%H%M%S%fZ}-{secrets.token_hex(6)}"


def atomic_write_text(path: Path, contents: str) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(contents)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    except BaseException:
        with suppress(FileNotFoundError):
            temporary_path.unlink()
        raise


class RunPersistence:
    def __init__(self, run_directory: Path, manifest: RunManifest) -> None:
        self.run_directory = run_directory
        self.manifest = manifest
        self._trial_lock = Lock()
        self._resource_lock = Lock()

    @property
    def manifest_path(self) -> Path:
        return self.run_directory / "manifest.json"

    @property
    def trials_path(self) -> Path:
        return self.run_directory / "trials.jsonl"

    @property
    def result_path(self) -> Path:
        return self.run_directory / "result.json"

    @property
    def resources_path(self) -> Path:
        return self.run_directory / "resources.jsonl"

    @classmethod
    def create(
        cls,
        output_root: Path,
        benchmark: BenchmarkSpec,
        cases: list[BenchmarkCase],
        ollama_version: str,
        *,
        started_at: datetime | None = None,
        run_id: str | None = None,
    ) -> "RunPersistence":
        start = started_at or datetime.now(UTC)
        identifier = run_id or generate_run_id(start)
        run_directory = output_root / identifier
        run_directory.mkdir(parents=True, exist_ok=False)

        trials_path = run_directory / "trials.jsonl"
        descriptor = os.open(trials_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

        if benchmark.resources.enabled:
            resources_path = run_directory / "resources.jsonl"
            descriptor = os.open(
                resources_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644
            )
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)

        manifest = RunManifest(
            schema_version="1.0",
            run_id=identifier,
            status="running",
            started_at=start,
            benchmark_spec=benchmark,
            dataset=BenchmarkDataset.model_validate(cases),
            python_version=platform.python_version(),
            operating_system=platform.system(),
            platform_information=platform.platform(),
            ollama_version=ollama_version,
        )
        persistence = cls(run_directory, manifest)
        persistence._write_manifest(manifest)
        return persistence

    def _write_manifest(self, manifest: RunManifest) -> None:
        atomic_write_text(self.manifest_path, manifest.model_dump_json(indent=2))
        self.manifest = manifest

    def append_trial(self, record: TrialRecord) -> None:
        encoded = (record.model_dump_json() + "\n").encode()
        with self._trial_lock:
            descriptor = os.open(self.trials_path, os.O_WRONLY | os.O_APPEND)
            try:
                written = os.write(descriptor, encoded)
                if written != len(encoded):
                    raise OSError("incomplete trial record write")
                os.fsync(descriptor)
            finally:
                os.close(descriptor)

    def append_resource(self, sample: ResourceSample) -> None:
        encoded = (sample.model_dump_json() + "\n").encode()
        with self._resource_lock:
            descriptor = os.open(self.resources_path, os.O_WRONLY | os.O_APPEND)
            try:
                written = os.write(descriptor, encoded)
                if written != len(encoded):
                    raise OSError("incomplete resource sample write")
                os.fsync(descriptor)
            finally:
                os.close(descriptor)

    def write_result(self, result: BenchmarkResult) -> None:
        atomic_write_text(self.result_path, result.model_dump_json(indent=2))

    def mark_completed(self, finished_at: datetime | None = None) -> None:
        manifest = RunManifest.model_validate(
            {
                **self.manifest.model_dump(),
                "status": "completed",
                "finished_at": finished_at or datetime.now(UTC),
                "terminal_error": None,
            }
        )
        self._write_manifest(manifest)

    def mark_failed(
        self,
        error: Exception,
        finished_at: datetime | None = None,
    ) -> None:
        manifest = RunManifest.model_validate(
            {
                **self.manifest.model_dump(),
                "status": "failed",
                "finished_at": finished_at or datetime.now(UTC),
                "terminal_error": ErrorInformation(
                    error_type=type(error).__name__,
                    message=str(error),
                ),
            }
        )
        self._write_manifest(manifest)


def load_run_manifest(path: Path) -> RunManifest:
    return RunManifest.model_validate_json(path.read_text(encoding="utf-8"))


def load_trial_records(path: Path) -> list[TrialRecord]:
    records: list[TrialRecord] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                records.append(TrialRecord.model_validate_json(line))
            except (ValidationError, ValueError) as error:
                raise ValueError(
                    f"invalid trial record at line {line_number}: {error}"
                ) from error
    return records


def load_resource_samples(path: Path) -> list[ResourceSample]:
    if not path.exists():
        return []
    samples: list[ResourceSample] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                samples.append(ResourceSample.model_validate_json(line))
            except (ValidationError, ValueError) as error:
                raise ValueError(
                    f"invalid resource sample at line {line_number}: {error}"
                ) from error
    return samples


def run_persisted_benchmark(
    backend: InferenceBackend,
    benchmark_path: Path,
    ollama_version: str,
    output_root: Path = Path("results"),
) -> tuple[BenchmarkResult, Path]:
    started_at = datetime.now(UTC)
    benchmark = load_benchmark(benchmark_path)
    cases = load_dataset(Path(benchmark.dataset), benchmark.scorer)
    persistence = RunPersistence.create(
        output_root,
        benchmark,
        cases,
        ollama_version,
        started_at=started_at,
    )

    result_written = False
    try:
        model_wall_durations_ns: dict[tuple[str, int], int] = {}
        model_peak_in_flight: dict[tuple[str, int], int] = {}
        resource_samples: list[ResourceSample] = []
        measurements = execute_benchmark(
            backend,
            benchmark,
            cases,
            record_trial=persistence.append_trial,
            model_wall_durations_ns=model_wall_durations_ns,
            model_peak_in_flight=model_peak_in_flight,
            record_resource=(
                persistence.append_resource if benchmark.resources.enabled else None
            ),
            resource_samples=resource_samples,
        )
        result = BenchmarkResult(
            schema_version="1.0",
            started_at=started_at,
            ended_at=datetime.now(UTC),
            benchmark_spec=benchmark,
            cases=cases,
            measurements=measurements,
            quality_summaries=aggregate_quality(measurements),
            performance_summaries=aggregate_performance(
                measurements, model_wall_durations_ns, model_peak_in_flight
            ),
            resource_summaries=aggregate_resources(resource_samples),
        )
        persistence.write_result(result)
        result_written = True
        persistence.mark_completed()
    except Exception as error:
        if result_written:
            with suppress(FileNotFoundError):
                persistence.result_path.unlink()
        with suppress(Exception):
            persistence.mark_failed(error)
        raise

    return result, persistence.run_directory
