"""Observed sweep metrics and inclusive threshold checks."""

from math import isfinite
from typing import Literal

from themis.config import AggregateObjectives, StrictModel, constraint_metric
from themis.reporting import ModelModeReport
from themis.resources import MEBIBYTE, GpuDeviceSummary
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


def peak_device(group: ModelModeReport) -> GpuDeviceSummary | None:
    resources = group.resource_summary
    return max(
        resources.gpu_devices if resources else [],
        key=lambda device: device.vram_used_bytes.peak,
        default=None,
    )


def observed_metrics(group: ModelModeReport) -> dict[str, float | None]:
    """Only compare percentiles covering every successful request."""

    def p95_ms(stats: DistributionStatistics | LatencyMetric | None) -> float | None:
        if stats is None or stats.sample_count != group.successful_trial_count:
            return None
        return stats.p95 / 1_000_000

    latency = group.latency_breakdown
    resources = group.resource_summary
    gpu = peak_device(group)
    metrics = {
        "p95_request_latency_ms": p95_ms(group.client_duration_ns),
        "p95_scheduled_to_completion_ms": p95_ms(
            latency.scheduled_to_completion_ns if latency else None
        ),
        "p95_ttft_ms": p95_ms(group.ttft_ns),
        "p95_estimated_tpot_ms": p95_ms(
            group.streaming.estimated_tpot_ns if group.streaming else None
        ),
        "failure_rate": group.failure_rate,
        "pass_rate": group.classification.accuracy,
        "goodput_rps": group.goodput.requests_per_second if group.goodput else None,
        "successful_rps": group.successful_requests_per_second,
        "peak_host_ram_mib": resources.system_ram_used_bytes.peak / MEBIBYTE
        if resources
        else None,
        "peak_device_vram_mib": gpu.vram_used_bytes.peak / MEBIBYTE if gpu else None,
    }
    return {
        name: value if value is not None and isfinite(value) else None
        for name, value in metrics.items()
    }


def evaluate_objectives(
    group: ModelModeReport,
    limits: AggregateObjectives,
) -> dict[str, ObjectiveCheck]:
    metrics = observed_metrics(group)
    return {
        name: check_threshold(
            metrics[constraint_metric(name)], threshold, minimum=name.startswith("min_")
        )
        for name, threshold in limits.model_dump(exclude_none=True).items()
    }
