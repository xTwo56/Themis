import os
import platform
import secrets
import tempfile
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Literal, Self

from pydantic import Field, ValidationError, field_validator, model_validator

from themis.arrivals import (
    TrafficPeriod,
    plan_arrivals,
    traffic_period,
    validate_schedule,
)
from themis.backend import InferenceBackend
from themis.config import (
    BenchmarkCase,
    BenchmarkDataset,
    BenchmarkSpec,
    CandidateBenchmarkSpec,
    StrictModel,
    load_benchmark,
    load_dataset,
)
from themis.resources import ResourceSample, aggregate_resources
from themis.runner import (
    BenchmarkResult,
    ErrorInformation,
    ModelMeasurement,
    ModelPerformanceSummary,
    TrialRecord,
    aggregate_performance,
    aggregate_quality,
    execute_benchmark,
)
from themis.workload import load_cases


class RunManifest(StrictModel):
    schema_version: Literal["1.0"]
    run_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    status: Literal["running", "interrupted", "completed", "failed"]
    started_at: datetime
    finished_at: datetime | None = None
    benchmark_spec: BenchmarkSpec | CandidateBenchmarkSpec
    dataset: BenchmarkDataset
    python_version: str = Field(min_length=1)
    operating_system: str = Field(min_length=1)
    platform_information: str = Field(min_length=1)
    ollama_version: str = Field(min_length=1)
    terminal_error: ErrorInformation | None = None
    dataset_fingerprint: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    execution_segments: list["ExecutionSegment"] = Field(default_factory=list)
    arrival_offsets_ns: list[int] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    traffic_periods: list[TrafficPeriod] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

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
        execution = self.benchmark_spec.execution
        validate_schedule(
            execution,
            len(self.dataset.root) * execution.repetitions,
            self.arrival_offsets_ns,
        )
        if self.traffic_periods != _traffic_periods(
            self.benchmark_spec, self.arrival_offsets_ns
        ):
            raise ValueError("traffic periods do not match the stored arrival schedule")
        if self.finished_at is not None and self.finished_at < self.started_at:
            raise ValueError("manifest finish timestamp cannot precede start timestamp")
        if self.status == "running":
            if self.finished_at is not None or self.terminal_error is not None:
                raise ValueError("running manifest cannot be finished")
        elif self.status == "interrupted":
            if self.finished_at is not None:
                raise ValueError("interrupted manifest cannot have a run finish time")
        elif self.status == "completed":
            if self.finished_at is None or self.terminal_error is not None:
                raise ValueError("completed manifest requires only a finish time")
        elif self.finished_at is None or self.terminal_error is None:
            raise ValueError("failed manifest requires finish time and error")
        segment_ids = [segment.id for segment in self.execution_segments]
        if len(segment_ids) != len(set(segment_ids)):
            raise ValueError("execution segment IDs must be unique")
        running_segments = [
            segment
            for segment in self.execution_segments
            if segment.status == "running"
        ]
        if self.status == "running" and self.execution_segments:
            if (
                len(running_segments) != 1
                or self.execution_segments[-1].status != "running"
            ):
                raise ValueError(
                    "running manifest requires one current execution segment"
                )
        elif self.status != "running" and running_segments:
            raise ValueError("only a running manifest may have a running segment")
        return self


def _traffic_periods(
    benchmark: BenchmarkSpec, offsets: list[int] | None
) -> list[TrafficPeriod] | None:
    burst = benchmark.execution.burst
    if burst is None or offsets is None:
        return None
    return [traffic_period(burst, offset) for offset in offsets]


class ExecutionSegment(StrictModel):
    id: str = Field(min_length=1)
    status: Literal["running", "interrupted", "completed", "failed"]
    started_at: datetime
    finished_at: datetime | None = None

    @field_validator("started_at", "finished_at")
    @classmethod
    def timestamps_are_utc(cls, value: datetime | None) -> datetime | None:
        if value is not None and (
            value.tzinfo is None or value.utcoffset() != timedelta(0)
        ):
            raise ValueError("execution-segment timestamps must be UTC")
        return value

    @model_validator(mode="after")
    def state_is_consistent(self) -> "ExecutionSegment":
        if self.status == "running" and self.finished_at is not None:
            raise ValueError("running execution segment cannot be finished")
        if self.status != "running" and self.finished_at is None:
            raise ValueError("finished execution segment requires a finish time")
        if self.finished_at is not None and self.finished_at < self.started_at:
            raise ValueError("execution segment cannot finish before it starts")
        return self


def dataset_fingerprint(dataset: BenchmarkDataset) -> str:
    encoded = dataset.model_dump_json().encode()
    return sha256(encoded).hexdigest()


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
        offsets = plan_arrivals(
            benchmark.execution, len(cases) * benchmark.execution.repetitions
        )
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

        dataset = BenchmarkDataset.model_validate(cases)
        manifest = RunManifest(
            schema_version="1.0",
            run_id=identifier,
            status="running",
            started_at=start,
            benchmark_spec=benchmark,
            dataset=dataset,
            arrival_offsets_ns=offsets,
            traffic_periods=_traffic_periods(benchmark, offsets),
            python_version=platform.python_version(),
            operating_system=platform.system(),
            platform_information=platform.platform(),
            ollama_version=ollama_version,
            dataset_fingerprint=dataset_fingerprint(dataset),
            execution_segments=[
                ExecutionSegment(
                    id="initial",
                    status="running",
                    started_at=start,
                )
            ],
        )
        persistence = cls(run_directory, manifest)
        persistence._write_manifest(manifest)
        return persistence

    @classmethod
    def open(cls, run_directory: Path) -> "RunPersistence":
        return cls(
            run_directory,
            load_run_manifest(run_directory / "manifest.json"),
        )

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
        finish = finished_at or datetime.now(UTC)
        manifest = RunManifest.model_validate(
            {
                **self.manifest.model_dump(),
                "status": "completed",
                "finished_at": finish,
                "terminal_error": None,
                "execution_segments": self._finish_current_segment("completed", finish),
            }
        )
        self._write_manifest(manifest)

    def mark_interrupted(
        self,
        error: BaseException | None = None,
        interrupted_at: datetime | None = None,
    ) -> None:
        finish = interrupted_at or datetime.now(UTC)
        manifest = RunManifest.model_validate(
            {
                **self.manifest.model_dump(),
                "status": "interrupted",
                "finished_at": None,
                "terminal_error": (
                    ErrorInformation(
                        error_type=type(error).__name__,
                        message=str(error),
                    )
                    if error is not None
                    else None
                ),
                "execution_segments": self._finish_current_segment(
                    "interrupted", finish
                ),
            }
        )
        self._write_manifest(manifest)

    def mark_running(
        self,
        segment_id: str,
        started_at: datetime | None = None,
    ) -> None:
        if self.manifest.status != "interrupted":
            raise ValueError("only interrupted runs can be resumed")
        start = started_at or datetime.now(UTC)
        manifest = RunManifest.model_validate(
            {
                **self.manifest.model_dump(),
                "status": "running",
                "finished_at": None,
                "terminal_error": None,
                "execution_segments": [
                    *self.manifest.execution_segments,
                    ExecutionSegment(id=segment_id, status="running", started_at=start),
                ],
            }
        )
        self._write_manifest(manifest)

    def mark_failed(
        self,
        error: Exception,
        finished_at: datetime | None = None,
    ) -> None:
        finish = finished_at or datetime.now(UTC)
        manifest = RunManifest.model_validate(
            {
                **self.manifest.model_dump(),
                "status": "failed",
                "finished_at": finish,
                "terminal_error": ErrorInformation(
                    error_type=type(error).__name__,
                    message=str(error),
                ),
                "execution_segments": self._finish_current_segment("failed", finish),
            }
        )
        self._write_manifest(manifest)

    def _finish_current_segment(
        self,
        status: Literal["interrupted", "completed", "failed"],
        finished_at: datetime,
    ) -> list[ExecutionSegment]:
        segments = list(self.manifest.execution_segments)
        if not segments:
            return segments
        if segments[-1].status != "running":
            return segments
        segments[-1] = segments[-1].model_copy(
            update={"status": status, "finished_at": finished_at}
        )
        return segments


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


class ResumeLock:
    def __init__(self, run_directory: Path) -> None:
        self.path = run_directory / ".resume.lock"
        self._descriptor: int | None = None

    def __enter__(self) -> Self:
        try:
            self._descriptor = os.open(
                self.path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o644,
            )
        except FileExistsError as error:
            raise RuntimeError("another resume operation holds the run lock") from error
        os.write(self._descriptor, f"{os.getpid()}\n".encode())
        os.fsync(self._descriptor)
        return self

    def __exit__(self, *args: object) -> None:
        if self._descriptor is not None:
            os.close(self._descriptor)
            self._descriptor = None
        with suppress(FileNotFoundError):
            self.path.unlink()


TrialPlanIdentity = tuple[str, str, int, int, float | None, str]


def reconstruct_trial_plan(manifest: RunManifest) -> dict[int, TrialPlanIdentity]:
    plan: dict[int, TrialPlanIdentity] = {}
    cases = manifest.dataset.root
    benchmark = manifest.benchmark_spec
    concurrency_levels = benchmark.execution.resolved_client_concurrency_levels
    trials_per_level = len(cases) * benchmark.execution.repetitions
    for model_index, model_name in enumerate(benchmark.models):
        for level_index, concurrency in enumerate(concurrency_levels):
            sequence = (
                model_index * len(concurrency_levels) + level_index
            ) * trials_per_level + 1
            for case in cases:
                for repetition in range(1, benchmark.execution.repetitions + 1):
                    plan[sequence] = (
                        model_name,
                        case.id,
                        repetition,
                        concurrency,
                        benchmark.execution.resolved_request_rate_per_second,
                        benchmark.execution.mode,
                    )
                    sequence += 1
    return plan


def validate_resume_artifacts(
    manifest: RunManifest,
    records: list[TrialRecord],
    resources: list[ResourceSample],
) -> set[int]:
    expected_fingerprint = dataset_fingerprint(manifest.dataset)
    if manifest.dataset_fingerprint not in (None, expected_fingerprint):
        raise ValueError("persisted dataset fingerprint does not match the manifest")
    dataset_path = manifest.benchmark_spec.dataset
    if dataset_path is not None and Path(dataset_path).exists():
        current_dataset = BenchmarkDataset.model_validate(
            load_dataset(Path(dataset_path), manifest.benchmark_spec.scorer)
        )
        if dataset_fingerprint(current_dataset) != expected_fingerprint:
            raise ValueError("configured dataset fingerprint has changed")

    return validate_stored_trials(manifest, records, resources)


def validate_stored_trials(
    manifest: RunManifest,
    records: list[TrialRecord],
    resources: list[ResourceSample],
) -> set[int]:
    """Check trial identities using only the persisted plan."""
    plan = reconstruct_trial_plan(manifest)
    completed: set[int] = set()
    offsets = manifest.arrival_offsets_ns
    origins: dict[tuple[str, str], int] = {}
    known_segments = {segment.id for segment in manifest.execution_segments} or {
        "initial"
    }
    expected_scorer = {
        "classification": "exact_match",
        "numeric_tolerance": "numeric_tolerance",
        "regex": "regex",
    }[
        manifest.benchmark_spec.scorer
        if isinstance(manifest.benchmark_spec.scorer, str)
        else manifest.benchmark_spec.scorer.type
    ]
    for record in records:
        if record.sequence_index in completed:
            raise ValueError(
                f"duplicate trial identity for sequence {record.sequence_index}"
            )
        expected = plan.get(record.sequence_index)
        actual = (
            record.model_name,
            record.case_id,
            record.repetition,
            record.client_concurrency or 1,
            record.request_rate_per_second,
            record.execution_mode,
        )
        if expected is None:
            raise ValueError(
                f"unknown trial identity at sequence {record.sequence_index}"
            )
        if actual != expected:
            raise ValueError(
                f"conflicting trial identity at sequence {record.sequence_index}"
            )
        if record.execution_segment_id not in known_segments:
            raise ValueError("trial references an unknown execution segment")
        periods = manifest.traffic_periods
        expected_period = (
            periods[(record.sequence_index - 1) % len(periods)] if periods else None
        )
        if record.traffic_period != expected_period:
            raise ValueError(
                "trial traffic period conflicts with the stored arrival schedule"
            )
        if offsets is not None and record.scheduled_offset_ns is not None:
            # A segment translates the phase schedule by a single constant even
            # when records were flushed in a different order from submission.
            original = offsets[(record.sequence_index - 1) % len(offsets)]
            shift = original - record.scheduled_offset_ns
            key = (record.model_name, record.execution_segment_id)
            if (
                shift < 0
                or (record.execution_segment_id == "initial" and shift != 0)
                or origins.setdefault(key, shift) != shift
            ):
                raise ValueError(
                    "trial offset conflicts with the stored arrival schedule"
                )
        if (
            record.measurement is not None
            and record.measurement.scorer_identity.name != expected_scorer
        ):
            raise ValueError("trial scorer is incompatible with the manifest")
        completed.add(record.sequence_index)
    for sample in resources:
        if sample.execution_segment_id not in known_segments:
            raise ValueError("resource sample references an unknown execution segment")
    return completed


def _segmented_wall_durations(
    records: list[TrialRecord],
) -> dict[tuple[str, int], int]:
    grouped: dict[tuple[str, int, str], list[TrialRecord]] = {}
    for record in records:
        grouped.setdefault(
            (
                record.model_name,
                record.client_concurrency or 1,
                record.execution_segment_id,
            ),
            [],
        ).append(record)
    durations: dict[tuple[str, int], int] = {}
    for (model_name, concurrency, _), segment_records in grouped.items():
        duration = max(
            1,
            int(
                (
                    max(record.finished_at for record in segment_records)
                    - min(record.started_at for record in segment_records)
                ).total_seconds()
                * 1_000_000_000
            ),
        )
        key = (model_name, concurrency)
        durations[key] = durations.get(key, 0) + duration
    return durations


def _peak_in_flight_by_phase(
    records: list[TrialRecord],
) -> dict[tuple[str, int], int]:
    grouped: dict[tuple[str, int, str], list[TrialRecord]] = {}
    for record in records:
        grouped.setdefault(
            (
                record.model_name,
                record.client_concurrency or 1,
                record.execution_segment_id,
            ),
            [],
        ).append(record)
    peaks: dict[tuple[str, int], int] = {}
    for (model_name, concurrency, _), segment_records in grouped.items():
        events = [
            event
            for record in segment_records
            for event in ((record.started_at, 1), (record.finished_at, -1))
        ]
        events.sort(key=lambda event: (event[0], -event[1]))
        active = 0
        peak = 0
        for _, delta in events:
            active += delta
            peak = max(peak, active)
        key = (model_name, concurrency)
        peaks[key] = max(peaks.get(key, 0), peak)
    return peaks


def _resumed_performance_summaries(
    measurements: list[ModelMeasurement],
    records: list[TrialRecord],
    backend_name: str,
) -> list[ModelPerformanceSummary]:
    walls = _segmented_wall_durations(records)
    record_groups: dict[tuple[str, int], list[TrialRecord]] = {}
    for record in records:
        record_groups.setdefault(
            (record.model_name, record.client_concurrency or 1), []
        ).append(record)
    summaries = aggregate_performance(
        measurements,
        walls,
        _peak_in_flight_by_phase(records),
        record_groups,
        backend_name=backend_name,
    )
    return [
        summary.model_copy(
            update={
                "measured_run_count": len(
                    record_groups[(summary.model_name, summary.client_concurrency)]
                ),
                "failed_run_count": sum(
                    record.status == "failed"
                    for record in record_groups[
                        (summary.model_name, summary.client_concurrency)
                    ]
                ),
                "failure_rate": sum(
                    record.status == "failed"
                    for record in record_groups[
                        (summary.model_name, summary.client_concurrency)
                    ]
                )
                / len(record_groups[(summary.model_name, summary.client_concurrency)]),
                "completed_trials_per_second": len(
                    record_groups[(summary.model_name, summary.client_concurrency)]
                )
                / (summary.measured_wall_duration_ns / 1_000_000_000),
                "achieved_requests_per_second": len(
                    record_groups[(summary.model_name, summary.client_concurrency)]
                )
                / (summary.measured_wall_duration_ns / 1_000_000_000),
            }
        )
        for summary in summaries
    ]


def resume_persisted_benchmark(
    backend: InferenceBackend,
    run_directory: Path,
    *,
    monotonic_ns: Callable[[], int] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> BenchmarkResult:
    with ResumeLock(run_directory):
        persistence = RunPersistence.open(run_directory)
        manifest = persistence.manifest
        if manifest.status != "interrupted":
            raise ValueError(
                f"run status {manifest.status!r} is not resumable; expected 'interrupted'"
            )
        expected_backend = manifest.benchmark_spec.backend.type
        if backend.identity.name != expected_backend:
            raise ValueError("inference backend is incompatible with the stored run")
        records = load_trial_records(persistence.trials_path)
        resources = load_resource_samples(persistence.resources_path)
        completed = validate_resume_artifacts(manifest, records, resources)
        plan = reconstruct_trial_plan(manifest)
        missing = set(plan) - completed
        segment_id = f"resume-{len(manifest.execution_segments) + 1}"
        persistence.mark_running(segment_id)
        try:
            execute_benchmark(
                backend,
                manifest.benchmark_spec,
                manifest.dataset.root,
                record_trial=persistence.append_trial,
                record_resource=(
                    persistence.append_resource
                    if manifest.benchmark_spec.resources.enabled
                    else None
                ),
                included_sequence_indices=missing,
                execution_segment_id=segment_id,
                arrival_offsets_ns=manifest.arrival_offsets_ns,
                monotonic_ns=monotonic_ns,
                sleep=sleep,
            )
            all_records = load_trial_records(persistence.trials_path)
            all_resources = load_resource_samples(persistence.resources_path)
            validate_resume_artifacts(persistence.manifest, all_records, all_resources)
            measurements = sorted(
                [
                    record.measurement
                    for record in all_records
                    if record.measurement is not None
                ],
                key=lambda measurement: measurement.sequence_index,
            )
            result = BenchmarkResult(
                schema_version="1.0",
                started_at=manifest.started_at,
                ended_at=datetime.now(UTC),
                benchmark_spec=manifest.benchmark_spec,
                cases=manifest.dataset.root,
                measurements=measurements,
                quality_summaries=aggregate_quality(measurements),
                performance_summaries=_resumed_performance_summaries(
                    measurements, all_records, expected_backend
                ),
                resource_summaries=aggregate_resources(all_resources),
            )
            persistence.write_result(result)
            persistence.mark_completed(result.ended_at)
            return result
        except Exception as error:
            with suppress(Exception):
                persistence.mark_failed(error)
            raise
        except BaseException as error:
            with suppress(Exception):
                persistence.mark_interrupted(error)
            raise


def run_persisted_benchmark(
    backend: InferenceBackend,
    benchmark_path: Path,
    ollama_version: str,
    output_root: Path = Path("results"),
) -> tuple[BenchmarkResult, Path]:
    started_at = datetime.now(UTC)
    benchmark = load_benchmark(benchmark_path)
    cases = load_cases(benchmark)
    return run_resolved_benchmark(
        backend, benchmark, cases, ollama_version, output_root, started_at=started_at
    )


def run_resolved_benchmark(
    backend: InferenceBackend,
    benchmark: BenchmarkSpec,
    cases: list[BenchmarkCase],
    ollama_version: str,
    output_root: Path,
    *,
    started_at: datetime | None = None,
    run_id: str | None = None,
    monotonic_ns: Callable[[], int] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> tuple[BenchmarkResult, Path]:
    """Execute an already validated workload through the normal durable run path."""
    started_at = started_at or datetime.now(UTC)
    persistence = RunPersistence.create(
        output_root,
        benchmark,
        cases,
        ollama_version,
        started_at=started_at,
        run_id=run_id,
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
            execution_segment_id="initial",
            arrival_offsets_ns=persistence.manifest.arrival_offsets_ns,
            monotonic_ns=monotonic_ns,
            sleep=sleep,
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
                measurements,
                model_wall_durations_ns,
                model_peak_in_flight,
                backend_name=benchmark.backend.type,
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
    except BaseException as error:
        if result_written:
            with suppress(FileNotFoundError):
                persistence.result_path.unlink()
        with suppress(Exception):
            persistence.mark_interrupted(error)
        raise

    return result, persistence.run_directory
