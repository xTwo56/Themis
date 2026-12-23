"""Inclusive threshold checks shared by sweep capacity and feasibility analysis."""

from typing import Literal

from themis.config import AggregateObjectives, StrictModel
from themis.reporting import ModelModeReport
from themis.runner import DistributionStatistics, LatencyMetric

Verdict = Literal["passed", "failed", "unavailable"]


class ObjectiveCheck(StrictModel):
    threshold: float
    observed: float | None
    status: Verdict


def check_threshold(
    observed: float | None, threshold: float, *, minimum: bool
) -> ObjectiveCheck:
    status = "unavailable"
    if observed is not None:
        passed = observed >= threshold if minimum else observed <= threshold
        status = "passed" if passed else "failed"
    return ObjectiveCheck(threshold=threshold, observed=observed, status=status)


def evaluate_objectives(
    group: ModelModeReport,
    limits: AggregateObjectives,
    *,
    additional_metrics: dict[str, float | None] | None = None,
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
    if additional_metrics:
        metrics.update(additional_metrics)
    return {
        name: check_threshold(metrics[name], threshold, minimum=name.startswith("min_"))
        for name, threshold in limits.model_dump(exclude_none=True).items()
    }
