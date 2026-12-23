"""Sequential execution and recovery of a planned benchmark sweep."""

from collections.abc import Callable
from contextlib import AbstractContextManager, suppress
from pathlib import Path

from themis.backend import InferenceBackend
from themis.config import BenchmarkSpec, LoadedSweep, load_sweep
from themis.persistence import (
    ResumeLock,
    atomic_write_text,
    generate_run_id,
    load_run_manifest,
    resume_persisted_benchmark,
    run_resolved_benchmark,
)
from themis.planning import prepare_sweep
from themis.reporting import export_benchmark_report, generate_stored_run_report
from themis.sweep_manifest import (
    SWEEP_MANIFEST,
    CandidateRun,
    SweepManifest,
    load_candidate_manifest,
    load_sweep_manifest,
)
from themis.sweep_reporting import write_sweep_report

BackendSession = Callable[[BenchmarkSpec], AbstractContextManager[InferenceBackend]]


def _save(directory: Path, manifest: SweepManifest) -> None:
    atomic_write_text(directory / SWEEP_MANIFEST, manifest.model_dump_json(indent=2))


def _execute(
    directory: Path,
    manifest: SweepManifest,
    session: BackendSession,
    progress: Callable[[str], None],
    diagnostics: bool,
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
                        manifest.dataset_for(candidate).root,
                        identity.version or "unknown",
                        directory,
                        run_id=candidate.run_id,
                    )
            export_benchmark_report(
                generate_stored_run_report(run, diagnostics=diagnostics), run
            )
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
        # A partial report must not mask the execution failure or interruption.
        with suppress(Exception):
            write_sweep_report(directory, diagnostics=diagnostics)
        raise
    # Reporting failures cannot change the durable execution outcome.
    write_sweep_report(directory, diagnostics=diagnostics)
    return directory


def run_sweep(
    path: Path | LoadedSweep,
    output_root: Path,
    session: BackendSession,
    progress: Callable[[str], None],
    *,
    diagnostics: bool = True,
) -> Path:
    sweep = path if isinstance(path, LoadedSweep) else load_sweep(path)
    plan, dataset = prepare_sweep(sweep)
    manifest = SweepManifest(
        schema_version="1.0",
        sweep_id=f"sweep-{generate_run_id()}",
        status="running",
        dataset=dataset,
        selection=sweep.selection,
        candidates=[
            CandidateRun(**candidate.model_dump(), run_id=generate_run_id())
            for candidate in plan.candidates
        ],
    )
    directory = output_root / manifest.sweep_id
    directory.mkdir(parents=True, exist_ok=False)
    with ResumeLock(directory):
        return _execute(directory, manifest, session, progress, diagnostics)


def resume_sweep(
    directory: Path,
    session: BackendSession,
    progress: Callable[[str], None],
    *,
    diagnostics: bool = True,
) -> Path:
    with ResumeLock(directory):
        manifest = load_sweep_manifest(directory)
        if manifest.status != "interrupted":
            raise ValueError(f"sweep status {manifest.status!r} is not resumable")
        for candidate in manifest.candidates:
            run = directory / candidate.run_id
            if candidate.status == "pending":
                if run.exists():
                    raise ValueError(
                        f"unexpected run directory for pending candidate: {run}"
                    )
                continue
            status = load_candidate_manifest(
                directory, candidate, manifest.dataset_for(candidate)
            ).status
            if status not in ("completed", "interrupted") or (
                candidate.status == "completed" and status != "completed"
            ):
                raise ValueError(f"incompatible child run status: {status}")
            candidate.status = status
            if status == "completed" and not (run / "report.json").exists():
                export_benchmark_report(
                    generate_stored_run_report(run, diagnostics=diagnostics), run
                )
        return _execute(directory, manifest, session, progress, diagnostics)
