"""Evaluate each sweep candidate against explicit limits, without pooling trials."""

from typing import Literal

from pydantic import Field

from themis.config import SelectionConstraints, StrictModel
from themis.objectives import ObjectiveCheck, check_threshold, evaluate_objectives
from themis.reporting import ModelModeReport
from themis.resources import MEBIBYTE
from themis.sweep_manifest import CandidateRun

Decision = Literal["feasible", "infeasible", "indeterminate"]


class ConstraintDecision(ObjectiveCheck):
    unit: Literal["ms", "requests/s", "fraction", "MiB"]
    scope: Literal["benchmark_host", "model_phase"]
    device_id: str | None = Field(default=None, exclude_if=lambda v: v is None)


class PhaseFeasibility(StrictModel):
    status: Decision
    checks: dict[str, ConstraintDecision]


class CandidateFeasibility(StrictModel):
    status: Decision
    incomplete_reason: str | None = None
    by_model: dict[str, PhaseFeasibility]


def _phase(
    group: ModelModeReport, constraints: SelectionConstraints, complete: bool
) -> PhaseFeasibility:
    resources = group.resource_summary if complete else None
    gpu = max(
        resources.gpu_devices if resources else [],
        key=lambda device: device.vram_used_bytes.peak,
        default=None,
    )
    if complete:
        results = evaluate_objectives(
            group,
            constraints,
            additional_metrics={
                "min_successful_rps": group.successful_requests_per_second,
                "max_peak_host_ram_mib": resources.system_ram_used_bytes.peak / MEBIBYTE
                if resources
                else None,
                "max_peak_device_vram_mib": gpu.vram_used_bytes.peak / MEBIBYTE
                if gpu
                else None,
            },
        )
    else:
        results = {
            name: check_threshold(None, threshold, minimum=name.startswith("min_"))
            for name, threshold in constraints.model_dump(exclude_none=True).items()
        }
    checks = {}
    for name, result in results.items():
        unit = {"ms": "ms", "rps": "requests/s", "rate": "fraction", "mib": "MiB"}[
            name.rsplit("_", 1)[1]
        ]
        checks[name] = ConstraintDecision(
            **result.model_dump(),
            unit=unit,
            scope="benchmark_host" if unit == "MiB" else "model_phase",
            device_id=gpu.device_id
            if gpu and name == "max_peak_device_vram_mib"
            else None,
        )
    outcomes = {check.status for check in checks.values()}
    status = "feasible"
    if "failed" in outcomes:
        status = "infeasible"
    elif "unavailable" in outcomes:
        status = "indeterminate"
    return PhaseFeasibility(status=status, checks=checks)


def evaluate_feasibility(
    candidate: CandidateRun,
    groups: list[ModelModeReport],
    constraints: SelectionConstraints,
) -> CandidateFeasibility:
    reason = None
    if candidate.status != "completed":
        reason = f"candidate {candidate.status}"
    elif (
        sum(group.total_trial_count for group in groups)
        != candidate.measured_trial_count
    ):
        reason = "incomplete trial count"
    # Sweep manifests prohibit nested concurrency levels, so each model has one phase.
    by_model = {
        group.model_name: _phase(group, constraints, reason is None) for group in groups
    }
    statuses = {phase.status for phase in by_model.values()}
    status = "indeterminate"
    if "infeasible" in statuses:
        status = "infeasible"
    elif statuses == {"feasible"}:
        status = "feasible"
    return CandidateFeasibility(
        status=status, incomplete_reason=reason, by_model=by_model
    )


def render_feasibility(result: CandidateFeasibility) -> list[str]:
    lines = [f"  Feasibility: {result.status}"]
    if result.incomplete_reason:
        lines.append(f"    {result.incomplete_reason}, partial evidence excluded")
    for model, phase in result.by_model.items():
        lines.append(f"    {model} phase: {phase.status}")
        for name, check in phase.checks.items():
            observed = (
                "unavailable" if check.observed is None else f"{check.observed:.6g}"
            )
            operator = ">=" if name.startswith("min_") else "<="
            scope = check.scope
            if check.device_id is not None:
                scope += f", GPU {check.device_id}"
            lines.append(
                f"      {name} ({scope}): observed {observed}, "
                f"required {operator} {check.threshold:g} {check.unit}, {check.status}"
            )
    return lines
