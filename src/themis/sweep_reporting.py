"""Offline candidate summaries and load comparisons for a persisted sweep."""

from pathlib import Path
from typing import Literal

from pydantic import Field

from themis.capacity import CapacityAnalysis, estimate_capacity
from themis.config import BenchmarkDataset, StrictModel, SweepSelection
from themis.diagnostics import render_diagnostics
from themis.feasibility import (
    CandidateFeasibility,
    evaluate_feasibility,
    render_feasibility,
)
from themis.goodput import render_goodput
from themis.pareto import ParetoAnalysis, analyze_pareto, comparison_key, render_pareto
from themis.persistence import (
    atomic_write_text,
    load_resource_samples,
    load_trial_records,
    validate_stored_trials,
)
from themis.reporting import (
    ModelModeReport,
    build_model_groups,
    render_latency_breakdown,
    render_resource_correlations,
    render_streaming,
    render_traffic_periods,
)
from themis.runner import DistributionStatistics
from themis.saturation import SaturationAnalysis, analyze_saturation, comparable_loads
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
    target_input_tokens: int | None = Field(default=None, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    groups: list[ModelModeReport] = Field(min_length=1)
    feasibility: CandidateFeasibility | None = Field(
        default=None, exclude_if=lambda v: v is None
    )


class SweepReport(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    sweep_id: str
    status: SweepStatus
    candidates: list[SweepCandidateReport] = Field(min_length=1)
    pareto: ParetoAnalysis | None = Field(default=None, exclude_if=lambda v: v is None)
    capacity: list[CapacityAnalysis] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    saturation: list[SaturationAnalysis] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )


def _candidate_report(
    directory: Path,
    candidate: CandidateRun,
    dataset: BenchmarkDataset,
    diagnostics: bool,
    selection: SweepSelection | None,
) -> tuple[SweepCandidateReport, str | None]:
    child = None
    run = directory / candidate.run_id
    records = []
    samples = []
    if run.exists() or candidate.status in ("completed", "interrupted"):
        child = load_candidate_manifest(directory, candidate, dataset)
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
    groups = build_model_groups(
        candidate.benchmark, records, samples, diagnostics=diagnostics
    )
    for group in groups:
        if not group.total_trial_count:
            group.failure_rate = None
    workload = candidate.benchmark.workload
    report = SweepCandidateReport(
        candidate_id=candidate.candidate_id,
        run_id=candidate.run_id,
        status=candidate.status,
        parameters=candidate.parameters,
        planned_trial_count=candidate.measured_trial_count,
        target_input_tokens=workload.target_input_tokens if workload else None,
        max_output_tokens=candidate.benchmark.generation.max_output_tokens,
        groups=groups,
        feasibility=evaluate_feasibility(candidate, groups, selection.constraints)
        if selection
        else None,
    )
    key = None
    if selection and selection.objectives and child and candidate.status == "completed":
        key = comparison_key(candidate, child, groups)
    return report, key


def generate_stored_sweep_report(
    directory: Path, *, diagnostics: bool = True
) -> SweepReport:
    """Rebuild each candidate in plan order, without relying on cached reports."""
    manifest = load_sweep_manifest(directory)
    observations = [
        _candidate_report(
            directory,
            candidate,
            manifest.dataset_for(candidate),
            diagnostics,
            manifest.selection,
        )
        for candidate in manifest.candidates
    ]
    candidates = [candidate for candidate, _ in observations]
    objectives = manifest.selection.objectives if manifest.selection else None
    curves = (
        comparable_loads(manifest, [c.groups for c in candidates])
        if diagnostics
        else []
    )
    return SweepReport(
        sweep_id=manifest.sweep_id,
        status=manifest.status,
        candidates=candidates,
        pareto=analyze_pareto(objectives, observations) if objectives else None,
        saturation=analyze_saturation(curves) if diagnostics else None,
        capacity=[estimate_capacity(curve) for curve in curves] if curves else None,
    )


def write_sweep_report(directory: Path, *, diagnostics: bool = True) -> SweepReport:
    report = generate_stored_sweep_report(directory, diagnostics=diagnostics)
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
        lines.append(
            f"  input target={candidate.target_input_tokens or 'n/a'}, "
            f"output budget={candidate.max_output_tokens or 'n/a'} tokens"
        )
        if candidate.feasibility:
            lines.extend(render_feasibility(candidate.feasibility))
        for group in candidate.groups:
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
                f"TTFT median/p95 (ms)={_timings(ttft)}"
            )
            lines.append(
                f"    achieved RPS={_value(group.achieved_requests_per_second)}, "
                f"prompt tok/s={_value(group.prompt_tokens_per_second)}, "
                f"output tok/s={_value(group.output_tokens_per_second)}"
            )
            if group.arrival_distribution is not None:
                lines.append(
                    f"    {group.arrival_distribution} arrivals, "
                    f"scheduled RPS={_value(group.realized_scheduled_requests_per_second)}"
                )
            lines.extend(render_goodput(group.goodput))
            lines.extend(render_latency_breakdown(group))
            lines.extend(render_resource_correlations(group))
            lines.extend(render_diagnostics(group.diagnostics))
            if group.streaming is not None:
                lines.extend(render_streaming(group.streaming))
            if group.traffic_periods is not None:
                lines.extend(render_traffic_periods(group.traffic_periods))
            inputs = group.prompt_token_count
            outputs = group.output_token_count
            short = group.below_budget_sequence_indices
            lines.append(
                f"    mean input tokens={_value(inputs.mean if inputs else None)}, "
                f"mean output tokens={_value(outputs.mean if outputs else None)}, "
                f"below budget={len(short) if short is not None else 'n/a'}"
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
    if report.pareto:
        lines.extend(render_pareto(report.pareto))
    if report.saturation:
        lines.extend(_render_saturation(report.saturation))
    if report.capacity:
        lines.extend(_render_capacity(report.capacity))
    return "\n".join(lines)


def _milliseconds(ns: float | None) -> str:
    return _value(ns / 1e6 if ns is not None else None)


def _render_saturation(analyses: list[SaturationAnalysis]) -> list[str]:
    lines = ["Saturation analysis (heuristic, cause unconfirmed)"]
    for analysis in analyses:
        cap = analysis.fixed_client_concurrency
        axis = f"offered RPS at concurrency={cap}" if cap else "closed-loop concurrency"
        lines.append(
            f"  {analysis.model_name} [{analysis.backend}] {axis}: {analysis.status.replace('_', ' ')}"
        )
        if not analysis.intervals:
            lines.append("    requires at least two comparable load levels")
        for point in analysis.points:
            evidence = (
                f"    {point.load:g} ({point.candidate_id}): {point.successful_trials} successes, "
                f"successful RPS={_value(point.successful_requests_per_second)}, "
                f"request p95 ms={_milliseconds(point.request_p95_ns)}, "
                f"goodput RPS={_value(point.goodput_requests_per_second)}, "
                f"failure rate={_value(point.failure_rate, '.1%')}"
            )
            if cap:
                evidence += (
                    f", scheduled-to-completion p95 ms={_milliseconds(point.scheduled_to_completion_p95_ns)}, "
                    f"delay p95 ms={_milliseconds(point.scheduling_delay_p95_ns)}, "
                    f"realized scheduled RPS={_value(point.realized_scheduled_requests_per_second)}, "
                    f"peak in flight={point.peak_in_flight_requests or 'n/a'}"
                )
            if point.exclusion_reason:
                evidence += f", excluded ({point.exclusion_reason})"
            lines.append(evidence)
        for interval in analysis.intervals:
            line = (
                f"    {interval.lower_load:g} to {interval.upper_load:g}: "
                f"{interval.status.replace('_', ' ')} ({interval.reason})"
            )
            if interval.possible_constraint:
                line += f", possible constraint: {interval.possible_constraint.replace('_', ' ')}"
            lines.append(line)
    return lines


def _render_capacity(analyses: list[CapacityAnalysis]) -> list[str]:
    lines = ["Workload capacity (tested loads only, sustained capacity unverified)"]
    for analysis in analyses:
        cap = analysis.fixed_client_concurrency
        axis = f"offered RPS at concurrency={cap}" if cap else "closed-loop concurrency"
        lines.append(
            f"  {analysis.model_name} [{analysis.backend}] {axis}: "
            f"{analysis.status.replace('_', ' ')}"
        )
        if analysis.status == "no_aggregate_objectives":
            continue
        lines.append(
            f"    highest aggregate SLO pass={_value(analysis.highest_slo_pass_load)}, "
            f"highest verified pass={_value(analysis.highest_passing_load)}, "
            f"next higher failure={_value(analysis.next_failing_load)}, "
            f"provisional estimate={_value(analysis.provisional_capacity_load)}"
        )
        for point in analysis.points:
            line = f"    {point.load:g} ({point.candidate_id}): {point.status}"
            if point.exclusion_reason:
                line += f" ({point.exclusion_reason})"
            lines.append(line)
            if point.load == analysis.highest_passing_load:
                lines.append(
                    f"      {point.successful_trials} successes in "
                    f"{_value(point.measured_wall_duration_ns / 1e9)} s, "
                    f"successful RPS={_value(point.successful_requests_per_second)}, "
                    f"goodput RPS={_value(point.goodput_requests_per_second)}, "
                    f"request p95 ms={_milliseconds(point.request_p95_ns)}, "
                    f"failure rate={_value(point.failure_rate, '.1%')}"
                )
            if point.rate_attainment:
                check = point.rate_attainment
                lines.append(
                    f"      realized scheduled RPS={_value(point.realized_scheduled_requests_per_second)}, "
                    f"attainment={_value(check.observed, '.1%')} (minimum {check.threshold:.0%}, {check.status}), "
                    f"scheduled-to-completion p95 ms={_milliseconds(point.scheduled_to_completion_p95_ns)}"
                )
            for name, check in point.aggregate_checks.items():
                lines.append(
                    f"      {name}: {_value(check.observed)} "
                    f"(threshold {check.threshold:g}, {check.status})"
                )
    return lines
