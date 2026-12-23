"""Offline evidence for tested workload limits. No interpolation or optimization."""

from typing import Literal

from themis.config import AggregateObjectives, StrictModel
from themis.reporting import ModelModeReport
from themis.runner import DistributionStatistics, LatencyMetric
from themis.saturation import LoadAxis, LoadPoint, LoadSeries

MIN_RATE_ATTAINMENT = 0.95
Verdict = Literal["passed", "failed", "unavailable"]


class ObjectiveCheck(StrictModel):
    threshold: float
    observed: float | None
    status: Verdict


class CapacityPoint(LoadPoint):
    measured_wall_duration_ns: int | None
    aggregate_checks: dict[str, ObjectiveCheck]
    rate_attainment: ObjectiveCheck | None
    status: Verdict


class CapacityAnalysis(StrictModel):
    model_name: str
    backend: str
    axis: LoadAxis
    fixed_client_concurrency: int | None
    points: list[CapacityPoint]
    highest_slo_pass_load: int | float | None
    highest_passing_load: int | float | None
    next_failing_load: int | float | None
    provisional_capacity_load: int | float | None
    status: Literal[
        "no_aggregate_objectives",
        "insufficient",
        "no_pass",
        "non_monotonic",
        "upper_bound_unobserved",
        "provisional",
    ]


def _check(
    observed: float | None, threshold: float, *, minimum: bool
) -> ObjectiveCheck:
    status = "unavailable"
    if observed is not None:
        passed = observed >= threshold if minimum else observed <= threshold
        status = "passed" if passed else "failed"
    return ObjectiveCheck(threshold=threshold, observed=observed, status=status)


def evaluate_objectives(
    group: ModelModeReport, limits: AggregateObjectives
) -> dict[str, ObjectiveCheck]:
    """Only compare percentiles covering every successful request."""

    def p95_ms(stats: DistributionStatistics | LatencyMetric | None) -> float | None:
        if stats is None or stats.sample_count != group.successful_trial_count:
            return None
        return stats.p95 / 1_000_000

    latency = group.latency_breakdown
    metrics = {
        "max_p95_request_latency_ms": p95_ms(group.client_duration_ns),
        "max_p95_scheduled_to_completion_ms": p95_ms(
            latency.scheduled_to_completion_ns if latency else None
        ),
        "max_p95_ttft_ms": p95_ms(group.ttft_ns),
        "max_p95_estimated_tpot_ms": p95_ms(
            group.streaming.estimated_tpot_ns if group.streaming else None
        ),
        "max_failure_rate": group.failure_rate,
        "min_pass_rate": group.classification.accuracy,
        "min_goodput_rps": group.goodput.requests_per_second if group.goodput else None,
    }
    return {
        name: _check(metrics[name], threshold, minimum=name.startswith("min_"))
        for name, threshold in limits.model_dump(exclude_none=True).items()
    }


def _evaluate(
    point: LoadPoint, group: ModelModeReport, curve: LoadSeries
) -> CapacityPoint:
    checks = {}
    attainment = None
    status = "unavailable"
    if not point.exclusion_reason:
        if curve.axis == "request_rate_per_second":
            realized = point.realized_scheduled_requests_per_second
            successful = point.successful_requests_per_second
            attainment = _check(
                successful / realized if realized and successful is not None else None,
                MIN_RATE_ATTAINMENT,
                minimum=True,
            )
        if curve.objectives:
            checks = evaluate_objectives(group, curve.objectives)
            outcomes = {check.status for check in checks.values()}
            if attainment:
                outcomes.add(attainment.status)
            # One known failure is decisive even if other observations are absent.
            if "failed" in outcomes:
                status = "failed"
            elif "unavailable" not in outcomes:
                status = "passed"

    return CapacityPoint(
        **point.model_dump(),
        measured_wall_duration_ns=group.measured_wall_duration_ns,
        aggregate_checks=checks,
        rate_attainment=attainment,
        status=status,
    )


def estimate_capacity(curve: LoadSeries) -> CapacityAnalysis:
    points = [_evaluate(point, group, curve) for point, group in curve.observations]
    slo_pass = max(
        (
            p.load
            for p in points
            if p.aggregate_checks
            and all(c.status == "passed" for c in p.aggregate_checks.values())
        ),
        default=None,
    )
    highest = max((p.load for p in points if p.status == "passed"), default=None)
    failures = [p.load for p in points if p.status == "failed"]
    next_failure = next(
        (load for load in failures if highest is not None and load > highest), None
    )
    if curve.objectives is None:
        status = "no_aggregate_objectives"
    elif highest is not None and any(load < highest for load in failures):
        status = "non_monotonic"
    elif any(p.status == "unavailable" for p in points) or len(points) < 2:
        status = "insufficient"
    elif highest is None:
        status = "no_pass"
    elif next_failure is None:
        status = "upper_bound_unobserved"
    else:
        status = "provisional"

    return CapacityAnalysis(
        model_name=curve.model_name,
        backend=curve.backend,
        axis=curve.axis,
        fixed_client_concurrency=curve.fixed_client_concurrency,
        points=points,
        highest_slo_pass_load=slo_pass,
        highest_passing_load=highest,
        next_failing_load=next_failure,
        provisional_capacity_load=highest if status == "provisional" else None,
        status=status,
    )
