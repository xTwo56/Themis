"""Exact Pareto comparisons of complete, feasible sweep measurements."""

import json
from collections import defaultdict
from hashlib import sha256
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from themis.config import ParetoObjective, StrictModel
from themis.objectives import observed_metrics
from themis.persistence import RunManifest
from themis.reporting import ModelModeReport
from themis.sweep_manifest import CandidateRun

if TYPE_CHECKING:
    from themis.sweep_reporting import SweepCandidateReport


class ParetoPoint(StrictModel):
    candidate_id: str
    comparison_group: int | None = None
    status: Literal["non_dominated", "dominated", "excluded"] = "excluded"
    values_by_model: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    exclusion_reason: str | None = None
    dominated_by: str | None = None
    strictly_better_metrics: list[str] = Field(default_factory=list)


class ParetoAnalysis(StrictModel):
    objectives: list[ParetoObjective]
    points: list[ParetoPoint]


def comparison_key(
    candidate: CandidateRun, child: RunManifest, groups: list[ModelModeReport]
) -> str:
    """Allow model choices and tuning knobs to vary, keeping the workload fixed."""
    settings = candidate.benchmark.model_dump(mode="json", exclude={"dataset"})
    if "model" in candidate.parameters and len(candidate.benchmark.models) == 1:
        settings.pop("models")
    for field in ("temperature", "context_length"):
        settings["generation"].pop(field)
    # Include the recorded schedule and environment, without exposing endpoint
    # details in the rendered group identifier.
    devices = sorted(
        {
            (d.device_id, d.name, d.vram_total_bytes.peak)
            for group in groups
            if group.resource_summary
            for d in group.resource_summary.gpu_devices
        }
    )
    encoded = json.dumps(
        (
            settings,
            child.dataset_fingerprint,
            child.arrival_offsets_ns,
            child.operating_system,
            child.platform_information,
            child.python_version,
            child.ollama_version,
            devices,
        ),
        sort_keys=True,
    )
    # Avoid retaining a full arrival schedule for every candidate.
    return sha256(encoded.encode()).hexdigest()


def _improvements(
    other: ParetoPoint,
    point: ParetoPoint,
    objectives: list[ParetoObjective],
) -> list[str]:
    """Return strict improvements only if the other point is nowhere worse."""
    better = []
    # Model order is fixed within a group, except for single-model alternatives.
    for (model, values), alternative in zip(
        point.values_by_model.items(), other.values_by_model.values(), strict=True
    ):
        for objective in objectives:
            name = objective.metric
            left, right = alternative[name], values[name]
            assert left is not None and right is not None
            if left == right:
                continue
            improved = (
                left < right if objective.direction == "minimize" else left > right
            )
            if not improved:
                return []
            better.append(f"{model}/{name}" if len(point.values_by_model) > 1 else name)
    return better


def analyze_pareto(
    objectives: list[ParetoObjective],
    observations: list[tuple["SweepCandidateReport", str | None]],
) -> ParetoAnalysis:
    points = []
    cohorts = defaultdict(list)
    for candidate, key in observations:
        point = ParetoPoint(candidate_id=candidate.candidate_id)
        points.append(point)
        feasibility = candidate.feasibility
        if candidate.status != "completed":
            point.exclusion_reason = f"candidate {candidate.status}"
            continue
        if feasibility is None or feasibility.status != "feasible":
            point.exclusion_reason = (
                feasibility.status if feasibility else "missing feasibility"
            )
            continue
        if key is None:
            point.exclusion_reason = "missing comparison metadata"
            continue
        missing = []
        for group in candidate.groups:
            metrics = observed_metrics(group)
            values = {o.metric: metrics[o.metric] for o in objectives}
            point.values_by_model[group.model_name] = values
            missing.extend(
                f"{group.model_name}/{name}"
                for name, value in values.items()
                if value is None
            )
        if missing:
            point.exclusion_reason = "unavailable: " + ", ".join(missing)
            continue
        cohorts[key].append(point)

    for index, peers in enumerate(cohorts.values(), 1):
        for point in peers:
            point.comparison_group = index
            point.status = "non_dominated"
            for other in peers:
                if other is point:
                    continue
                better = _improvements(other, point, objectives)
                if better:
                    # One witness in plan order suffices, even if it too is dominated.
                    point.status = "dominated"
                    point.dominated_by = other.candidate_id
                    point.strictly_better_metrics = better
                    break
    return ParetoAnalysis(objectives=objectives, points=points)


def render_pareto(analysis: ParetoAnalysis) -> list[str]:
    lines = [
        "Pareto frontiers (observed values only, statistical significance untested)",
        "  " + ", ".join(f"{o.direction} {o.metric}" for o in analysis.objectives),
    ]
    if any(o.metric.endswith("_mib") for o in analysis.objectives):
        lines.append("  Memory scope: benchmark_host, sampled during each phase")
    for point in analysis.points:
        label = f"group {point.comparison_group}, " if point.comparison_group else ""
        lines.append(f"  {point.candidate_id}: {label}{point.status.replace('_', '-')}")
        for model, values in point.values_by_model.items():
            lines.append(
                f"    {model}: "
                + ", ".join(
                    f"{metric}={value if value is not None else 'unavailable'}"
                    for metric, value in values.items()
                )
            )
        if point.exclusion_reason:
            lines.append(f"    {point.exclusion_reason}")
        if point.dominated_by:
            lines.append(
                f"    dominated by {point.dominated_by}, strictly better on "
                + ", ".join(point.strictly_better_metrics)
            )
    return lines
