"""Sequential execution and recovery of a planned benchmark sweep."""

from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from themis.backend import InferenceBackend
from themis.config import (
    BenchmarkDataset,
    BenchmarkSpec,
    LoadedSweep,
    StrictModel,
    load_sweep,
)
from themis.persistence import (
    ResumeLock,
    atomic_write_text,
    dataset_fingerprint,
    generate_run_id,
    load_run_manifest,
    resume_persisted_benchmark,
    run_resolved_benchmark,
)
from themis.planning import ExperimentCandidate, candidate_id, prepare_sweep
from themis.reporting import export_benchmark_report, generate_stored_run_report

BackendSession = Callable[[BenchmarkSpec], AbstractContextManager[InferenceBackend]]
SweepStatus = Literal["running", "interrupted", "completed", "failed"]
SWEEP_MANIFEST = "sweep.json"


class CandidateRun(ExperimentCandidate):
    # The run ID is also the relative directory name, reserved before execution.
    run_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    status: SweepStatus | Literal["pending"] = "pending"


class SweepManifest(StrictModel):
    schema_version: Literal["1.0"]
    sweep_id: str
    status: SweepStatus
    dataset: BenchmarkDataset
    candidates: list[CandidateRun] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_plan(self) -> Self:
        if len({c.run_id for c in self.candidates}) != len(self.candidates):
            raise ValueError("duplicate sweep run ID")
        if len({c.candidate_id for c in self.candidates}) != len(self.candidates):
            raise ValueError("duplicate sweep candidate ID")
        fingerprint = dataset_fingerprint(self.dataset)
        for candidate in self.candidates:
            spec = candidate.benchmark
            if candidate_id(spec, fingerprint) != candidate.candidate_id:
                raise ValueError(
                    "sweep configuration or dataset does not match candidate ID"
                )
            if spec.execution.client_concurrency_levels is not None:
                raise ValueError("a sweep cannot nest client_concurrency_levels")
            trials = (
                len(spec.models) * len(self.dataset.root) * spec.execution.repetitions
            )
            if candidate.measured_trial_count != trials:
                raise ValueError("sweep candidate trial count does not match its plan")
        return self


def _save(directory: Path, manifest: SweepManifest) -> None:
    atomic_write_text(directory / SWEEP_MANIFEST, manifest.model_dump_json(indent=2))


def _child_status(
    directory: Path, candidate: CandidateRun, fingerprint: str
) -> SweepStatus:
    child = load_run_manifest(directory / candidate.run_id / "manifest.json")
    if (
        child.run_id != candidate.run_id
        or child.benchmark_spec.model_dump() != candidate.benchmark.model_dump()
        or child.dataset_fingerprint != fingerprint
        or dataset_fingerprint(child.dataset) != fingerprint
    ):
        raise ValueError(f"run {candidate.run_id} does not match its sweep candidate")
    return child.status


def _execute(
    directory: Path,
    manifest: SweepManifest,
    session: BackendSession,
    progress: Callable[[str], None],
) -> Path:
    try:
        manifest.status = "running"
        _save(directory, manifest)
        total = sum(c.measured_trial_count for c in manifest.candidates)
        progress(f"Sweep: {directory} ({total} measured trials)")
        for index, candidate in enumerate(manifest.candidates, 1):
            label = (
                f"[{index}/{len(manifest.candidates)}] {candidate.candidate_id[:12]}"
            )
            if candidate.status == "completed":
                progress(f"{label} already completed")
                continue
            run = directory / candidate.run_id
            resume = candidate.status == "interrupted"
            candidate.status = "running"
            _save(directory, manifest)
            progress(
                f"{label} {'resuming' if resume else 'starting'} {candidate.parameters}"
            )
            with session(candidate.benchmark) as backend:
                identity = backend.health_check()
                if resume:
                    resume_persisted_benchmark(backend, run)
                else:
                    run_resolved_benchmark(
                        backend,
                        candidate.benchmark,
                        manifest.dataset.root,
                        identity.version or "unknown",
                        directory,
                        run_id=candidate.run_id,
                    )
            export_benchmark_report(generate_stored_run_report(run), run)
            candidate.status = "completed"
            _save(directory, manifest)
            progress(f"{label} completed")
        manifest.status = "completed"
        _save(directory, manifest)
    except BaseException as error:
        manifest.status = "failed" if isinstance(error, Exception) else "interrupted"
        for candidate in manifest.candidates:
            if candidate.status != "running":
                continue
            # The child may already be durable even if report export or the
            # parent's next checkpoint was interrupted.
            path = directory / candidate.run_id / "manifest.json"
            if path.exists():
                candidate.status = load_run_manifest(path).status
                if candidate.status == "interrupted":
                    # A failed health check or resume preflight did not execute
                    # a new trial. Keep the existing interrupted run resumable.
                    manifest.status = "interrupted"
            else:
                candidate.status = (
                    "failed" if isinstance(error, Exception) else "pending"
                )
        _save(directory, manifest)
        raise
    return directory


def run_sweep(
    path: Path | LoadedSweep,
    output_root: Path,
    session: BackendSession,
    progress: Callable[[str], None],
) -> Path:
    plan, dataset = prepare_sweep(
        path if isinstance(path, LoadedSweep) else load_sweep(path)
    )
    manifest = SweepManifest(
        schema_version="1.0",
        sweep_id=f"sweep-{generate_run_id()}",
        status="running",
        dataset=dataset,
        candidates=[
            CandidateRun(**candidate.model_dump(), run_id=generate_run_id())
            for candidate in plan.candidates
        ],
    )
    directory = output_root / manifest.sweep_id
    directory.mkdir(parents=True, exist_ok=False)
    with ResumeLock(directory):
        return _execute(directory, manifest, session, progress)


def resume_sweep(
    directory: Path,
    session: BackendSession,
    progress: Callable[[str], None],
) -> Path:
    with ResumeLock(directory):
        manifest = SweepManifest.model_validate_json(
            (directory / SWEEP_MANIFEST).read_text(encoding="utf-8")
        )
        if manifest.status != "interrupted":
            raise ValueError(f"sweep status {manifest.status!r} is not resumable")
        fingerprint = dataset_fingerprint(manifest.dataset)
        for candidate in manifest.candidates:
            run = directory / candidate.run_id
            if candidate.status == "pending":
                if run.exists():
                    raise ValueError(
                        f"unexpected run directory for pending candidate: {run}"
                    )
                continue
            status = _child_status(directory, candidate, fingerprint)
            if status not in ("completed", "interrupted") or (
                candidate.status == "completed" and status != "completed"
            ):
                raise ValueError(f"incompatible child run status: {status}")
            candidate.status = status
            if status == "completed" and not (run / "report.json").exists():
                export_benchmark_report(generate_stored_run_report(run), run)
        return _execute(directory, manifest, session, progress)
