"""Request qualification from persisted, paired trial evidence."""

from collections import Counter

from pydantic import Field

from themis.config import RequestObjectives, StrictModel
from themis.runner import TrialRecord


class GoodputStatistics(StrictModel):
    requirements: RequestObjectives
    qualifying_count: int = Field(ge=0)
    violating_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    unevaluable_count: int = Field(ge=0)
    violation_counts: dict[str, int]
    unavailable_counts: dict[str, int]
    measured_wall_duration_ns: int | None = Field(gt=0)
    requests_per_second: float | None = Field(ge=0)


def measure_goodput(
    records: list[TrialRecord], requirements: RequestObjectives, wall_ns: int | None
) -> GoodputStatistics:
    violations = Counter()
    unavailable = Counter()
    qualifying = violating = failed = unevaluable = 0
    for record in records:
        if record.status == "failed":
            failed += 1
            continue
        m = record.measurement
        assert m is not None
        timing = m.stream_timing
        limits = (
            (
                "request_latency",
                m.client_duration_ns,
                requirements.max_request_latency_ms,
            ),
            (
                "scheduled_to_completion",
                m.scheduled_to_completion_ns,
                requirements.max_scheduled_to_completion_ms,
            ),
            ("ttft", m.ttft_ns, requirements.max_ttft_ms),
            (
                "estimated_tpot",
                timing.estimated_tpot_ns if timing else None,
                requirements.max_estimated_tpot_ms,
            ),
        )
        missing = []
        breached = []
        for name, value_ns, limit_ms in limits:
            if limit_ms is None:
                continue
            if value_ns is None:
                missing.append(name)
            elif value_ns / 1_000_000 > limit_ms:
                breached.append(name)
        if requirements.require_correct and not m.is_correct:
            breached.append("correctness")
        violations.update(breached)
        unavailable.update(missing)
        # A known violation rules out qualification even with incomplete evidence.
        if breached:
            violating += 1
        elif missing:
            unevaluable += 1
        else:
            qualifying += 1

    return GoodputStatistics(
        requirements=requirements,
        measured_wall_duration_ns=wall_ns or None,
        qualifying_count=qualifying,
        violating_count=violating,
        failed_count=failed,
        unevaluable_count=unevaluable,
        violation_counts=dict(violations),
        unavailable_counts=dict(unavailable),
        requests_per_second=qualifying * 1_000_000_000 / wall_ns
        if records and wall_ns and not unevaluable
        else None,
    )


def render_goodput(stats: GoodputStatistics | None) -> list[str]:
    if stats is None:
        return []
    rate = stats.requests_per_second
    value = "unavailable" if rate is None else f"{rate:.4g} requests/s"
    lines = [
        (
            f"    goodput: {value}, qualifying={stats.qualifying_count}, "
            f"violating={stats.violating_count}, failed={stats.failed_count}, "
            f"unevaluable={stats.unevaluable_count}"
        )
    ]
    if stats.measured_wall_duration_ns is None:
        lines.append("      measured wall duration unavailable")
    for label, counts in (
        ("violations", stats.violation_counts),
        ("unavailable measurements", stats.unavailable_counts),
    ):
        if counts:
            lines.append(
                f"      {label}: " + ", ".join(f"{k}={v}" for k, v in counts.items())
            )
    return lines
