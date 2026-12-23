"""Descriptive comparisons of adjacent, independently measured sweep loads."""

import json
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

from themis.config import AggregateObjectives, StrictModel
from themis.reporting import ModelModeReport
from themis.sweep_manifest import CandidateRun, SweepManifest

MIN_SUCCESSES = 20
MIN_LOAD_RATIO = 1.20
PLATEAU_TOLERANCE = 0.10
MIN_TAIL_RATIO = 1.25
DISPATCH_DELAY_RATIO = 0.20
LoadAxis = Literal["request_rate_per_second", "client_concurrency"]


class LoadPoint(StrictModel):
    candidate_id: str
    load: int | float
    successful_trials: int
    successful_requests_per_second: float | None
    request_p95_ns: float | None
    scheduled_to_completion_p95_ns: float | None
    scheduling_delay_p95_ns: float | None
    peak_in_flight_requests: int | None
    realized_scheduled_requests_per_second: float | None
    goodput_requests_per_second: float | None
    failure_rate: float | None
    exclusion_reason: str | None


class LoadInterval(StrictModel):
    lower_load: int | float
    upper_load: int | float
    status: Literal["potential_saturation", "not_observed", "insufficient"]
    reason: str
    throughput_ratio: float | None = None
    latency_ratio: float | None = None
    possible_constraint: (
        Literal["client_concurrency", "dispatch", "inference_server"] | None
    ) = None


class SaturationAnalysis(StrictModel):
    model_name: str
    backend: str
    axis: LoadAxis
    fixed_client_concurrency: int | None
    latency_metric: Literal["request_p95_ns", "scheduled_to_completion_p95_ns"]
    points: list[LoadPoint]
    intervals: list[LoadInterval]
    status: Literal["potential_saturation", "not_observed", "insufficient"]


def _point(candidate: CandidateRun, group: ModelModeReport) -> LoadPoint:
    execution = candidate.benchmark.execution
    rate = execution.resolved_request_rate_per_second
    request = group.client_duration_ns
    scheduled = (
        group.latency_breakdown.scheduled_to_completion_ns
        if group.latency_breakdown
        else None
    )
    delay = group.scheduling_delay_ns
    reason = None
    if candidate.status != "completed":
        reason = f"candidate {candidate.status}"
    elif execution.burst is not None:
        reason = "bursty traffic has multiple load phases"
    elif group.successful_trial_count < MIN_SUCCESSES:
        reason = f"requires {MIN_SUCCESSES} successful requests"
    elif not group.successful_requests_per_second:
        reason = "missing measured wall time"
    elif not request or request.sample_count != group.successful_trial_count:
        reason = "incomplete request timing"
    elif rate is not None and (
        not scheduled or scheduled.sample_count != group.successful_trial_count
    ):
        reason = "incomplete scheduled-to-completion timing"

    return LoadPoint(
        candidate_id=candidate.candidate_id,
        load=rate if rate is not None else group.client_concurrency,
        successful_trials=group.successful_trial_count,
        successful_requests_per_second=group.successful_requests_per_second,
        request_p95_ns=request.p95 if request else None,
        scheduled_to_completion_p95_ns=scheduled.p95 if scheduled else None,
        scheduling_delay_p95_ns=delay.p95 if delay else None,
        peak_in_flight_requests=group.peak_in_flight_requests,
        realized_scheduled_requests_per_second=group.realized_scheduled_requests_per_second,
        goodput_requests_per_second=group.goodput.requests_per_second
        if group.goodput
        else None,
        failure_rate=group.failure_rate,
        exclusion_reason=reason,
    )


def _compare(low: LoadPoint, high: LoadPoint, cap: int | None) -> LoadInterval:
    interval = LoadInterval(
        lower_load=low.load,
        upper_load=high.load,
        status="insufficient",
        reason="excluded endpoint",
    )
    if low.exclusion_reason or high.exclusion_reason:
        return interval
    if high.load / low.load < MIN_LOAD_RATIO:
        interval.reason = f"load step below {MIN_LOAD_RATIO - 1:.0%}"
        return interval
    if cap is not None:
        before = low.realized_scheduled_requests_per_second
        after = high.realized_scheduled_requests_per_second
        if before is None or after is None or after <= before:
            interval.reason = "realized scheduled rate increase unconfirmed"
            return interval
        tail_before, tail_after = (
            low.scheduled_to_completion_p95_ns,
            high.scheduled_to_completion_p95_ns,
        )
    else:
        tail_before, tail_after = low.request_p95_ns, high.request_p95_ns

    assert low.successful_requests_per_second and high.successful_requests_per_second
    assert tail_before and tail_after
    interval.throughput_ratio = (
        high.successful_requests_per_second / low.successful_requests_per_second
    )
    interval.latency_ratio = tail_after / tail_before
    interval.status = "not_observed"
    if not 1 - PLATEAU_TOLERANCE <= interval.throughput_ratio <= 1 + PLATEAU_TOLERANCE:
        interval.reason = "successful throughput outside plateau band"
    elif interval.latency_ratio < MIN_TAIL_RATIO:
        interval.reason = f"p95 increase below {MIN_TAIL_RATIO - 1:.0%}"
    else:
        interval.status = "potential_saturation"
        interval.reason = "successful throughput plateau with rising p95"
        # A queued client can inflate scheduled latency before inference starts.
        assert high.request_p95_ns and low.request_p95_ns
        if cap is not None and (
            (high.scheduling_delay_p95_ns or 0) >= DISPATCH_DELAY_RATIO * tail_after
            or high.request_p95_ns < MIN_TAIL_RATIO * low.request_p95_ns
        ):
            interval.possible_constraint = (
                "client_concurrency"
                if (high.peak_in_flight_requests or 0) >= cap
                else "dispatch"
            )
        else:
            interval.possible_constraint = "inference_server"
    return interval


@dataclass
class LoadSeries:
    model_name: str
    backend: str
    axis: LoadAxis
    fixed_client_concurrency: int | None
    objectives: AggregateObjectives | None
    observations: list[tuple[LoadPoint, ModelModeReport]]


def comparable_loads(
    manifest: SweepManifest, groups: list[list[ModelModeReport]]
) -> list[LoadSeries]:
    """Keep both analyses on the same ordered candidates and validated statistics."""
    # Sweep parameters identify the experiment; use resolved settings for comparison.
    if not any(
        {"request_rate_per_second", "client_concurrency"}.intersection(
            candidate.parameters
        )
        for candidate in manifest.candidates
    ):
        return []

    # The manifest validates one shared file dataset or a fingerprint per synthetic workload.
    series = {}
    for candidate, phases in zip(manifest.candidates, groups, strict=True):
        spec = candidate.benchmark
        rate = spec.execution.resolved_request_rate_per_second
        axis: LoadAxis = (
            "request_rate_per_second" if rate is not None else "client_concurrency"
        )
        fixed = spec.model_dump(mode="json", exclude={"models", "dataset"})
        fixed["execution"].pop(axis, None)
        settings = json.dumps(fixed, sort_keys=True)
        cap = spec.execution.client_concurrency if rate is not None else None
        for group in phases:
            key = (
                group.model_name,
                spec.backend.type,
                axis,
                cap,
                settings,
                candidate.dataset_fingerprint,
            )
            if key not in series:
                series[key] = LoadSeries(
                    group.model_name,
                    spec.backend.type,
                    axis,
                    cap,
                    spec.objectives.aggregate if spec.objectives else None,
                    [],
                )
            series[key].observations.append((_point(candidate, group), group))

    for curve in series.values():
        curve.observations.sort(key=lambda item: (item[0].load, item[0].candidate_id))
    return list(series.values())


def analyze_saturation(curves: list[LoadSeries]) -> list[SaturationAnalysis]:
    analyses = []
    for curve in curves:
        points = [point for point, _ in curve.observations]
        cap = curve.fixed_client_concurrency
        intervals = [_compare(a, b, cap) for a, b in pairwise(points)]
        statuses = {item.status for item in intervals}
        status = "insufficient"
        if "potential_saturation" in statuses:
            status = "potential_saturation"
        elif "not_observed" in statuses:
            status = "not_observed"
        analyses.append(
            SaturationAnalysis(
                model_name=curve.model_name,
                backend=curve.backend,
                axis=curve.axis,
                fixed_client_concurrency=cap,
                latency_metric="scheduled_to_completion_p95_ns"
                if cap is not None
                else "request_p95_ns",
                points=points,
                intervals=intervals,
                status=status,
            )
        )
    return analyses
