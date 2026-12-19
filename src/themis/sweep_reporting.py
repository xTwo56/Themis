"""Offline, candidate-local summaries of a persisted sweep."""

from pathlib import Path
from typing import Literal

from pydantic import Field

from themis.config import StrictModel
from themis.persistence import (
    atomic_write_text,
    dataset_fingerprint,
    load_resource_samples,
    load_trial_records,
    validate_stored_trials,
)
from themis.reporting import ModelModeReport, build_model_groups
from themis.runner import DistributionStatistics
from themis.sweep_manifest import (
    CandidateRun,
    SweepStatus,
    load_candidate_manifest,
    load_sweep_manifest,
)


class SweepCandidateReport(StrictModel):
    candidate_id: str
    run_id: str
    status: SweepStatus | Literal["pending"]
    parameters: dict[str, str | int | float]
    planned_trial_count: int = Field(ge=0)
    groups: list[ModelModeReport] = Field(min_length=1)


class SweepReport(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    sweep_id: str
    status: SweepStatus
    candidates: list[SweepCandidateReport] = Field(min_length=1)


def _candidate_report(
    directory: Path, candidate: CandidateRun, fingerprint: str
) -> SweepCandidateReport:
    run = directory / candidate.run_id
    records = []
    samples = []
    if run.exists() or candidate.status in ("completed", "interrupted"):
        child = load_candidate_manifest(directory, candidate, fingerprint)
        if candidate.status not in ("running", child.status):
            raise ValueError(f"inconsistent status for run {candidate.run_id}")
        records = load_trial_records(run / "trials.jsonl")
        samples = load_resource_samples(run / "resources.jsonl")
        validate_stored_trials(child, records, samples)
        if (
            child.status == "completed"
            and len(records) != candidate.measured_trial_count
        ):
            raise ValueError(
                f"incomplete trial records for completed run {child.run_id}"
            )

    # Pending candidates and setup failures can have no child directory at all.
    groups = build_model_groups(candidate.benchmark, records, samples)
    for group in groups:
        if not group.total_trial_count:
            group.failure_rate = None
    return SweepCandidateReport(
        candidate_id=candidate.candidate_id,
        run_id=candidate.run_id,
        status=candidate.status,
        parameters=candidate.parameters,
        planned_trial_count=candidate.measured_trial_count,
        groups=groups,
    )


def generate_stored_sweep_report(directory: Path) -> SweepReport:
    """Rebuild each candidate in plan order, without relying on cached reports."""
    manifest = load_sweep_manifest(directory)
    fingerprint = dataset_fingerprint(manifest.dataset)
    return SweepReport(
        sweep_id=manifest.sweep_id,
        status=manifest.status,
        candidates=[
            _candidate_report(directory, candidate, fingerprint)
            for candidate in manifest.candidates
        ],
    )


def write_sweep_report(directory: Path) -> SweepReport:
    report = generate_stored_sweep_report(directory)
    atomic_write_text(directory / "report.json", report.model_dump_json(indent=2))
    return report


def _value(value: float | None, spec: str = ".3g") -> str:
    return "n/a" if value is None else format(value, spec)


def _timings(stats: DistributionStatistics | None) -> str:
    if stats is None:
        return "n/a"
    return f"{stats.median / 1e6:.2f}/{stats.p95 / 1e6:.2f}"


def render_sweep_report(report: SweepReport) -> str:
    lines = [f"Sweep: {report.sweep_id} ({report.status})"]
    for candidate in report.candidates:
        parameters = ", ".join(f"{k}={v}" for k, v in candidate.parameters.items())
        lines.append(f"{candidate.candidate_id} ({candidate.status}) {parameters}")
        for group in candidate.groups:
            latency = group.client_duration_ns
            ttft = group.ttft_ns
            score = group.scoring.mean_score if group.scoring else None
            lines.append(
                f"  {group.model_name} [{group.execution_mode}] "
                f"concurrency={group.client_concurrency}, "
                f"offered RPS={_value(group.offered_requests_per_second)}, "
                f"{group.total_trial_count} trials, "
                f"failure rate={_value(group.failure_rate, '.1%')}"
            )
            lines.append(
                f"    score={_value(score)}, "
                f"pass rate={_value(group.classification.accuracy, '.1%')}, "
                f"latency median/p95 (ms)={_timings(latency)}, "
                f"TTFT median/p95 (ms)={_timings(ttft)}"
            )
            lines.append(
                f"    achieved RPS={_value(group.achieved_requests_per_second)}, "
                f"prompt tok/s={_value(group.prompt_tokens_per_second)}, "
                f"output tok/s={_value(group.output_tokens_per_second)}"
            )
            resources = group.resource_summary
            if resources:
                lines.append(
                    f"    peak CPU={resources.system_cpu_percent.peak:g}%, "
                    f"RAM={resources.system_ram_used_bytes.peak / 1048576:.1f} MiB, "
                    f"RSS={resources.process_rss_bytes.peak / 1048576:.1f} MiB"
                )
                for gpu in resources.gpu_devices:
                    lines.append(
                        f"    GPU {gpu.device_id} peak={gpu.utilization_percent.peak:g}%, "
                        f"VRAM={gpu.vram_used_bytes.peak / 1048576:.1f} MiB"
                    )
    return "\n".join(lines)
