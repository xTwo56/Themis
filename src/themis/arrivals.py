"""Finite, phase-relative deadlines, independent of request completion."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import pairwise
from math import isfinite
from random import Random
from typing import Literal, Protocol

from pydantic import Field

from themis.config import BurstConfig, ExecutionConfig, StrictModel


class ArrivalSchedule(Protocol):
    def offsets_ns(self, rate: float, count: int) -> list[int]: ...


class DeterministicSchedule:
    def offsets_ns(self, rate: float, count: int) -> list[int]:
        interval_ns = 1_000_000_000 / rate
        return [round(index * interval_ns) for index in range(count)]


def _sample_offsets(count: int, interval_seconds: Callable[[], float]) -> list[int]:
    # Start immediately. Round cumulative deadlines rather than individual gaps.
    elapsed = 0.0
    offsets = []
    for index in range(count):
        if index:
            elapsed += interval_seconds()
        offsets.append(round(elapsed * 1_000_000_000))
    return offsets


@dataclass(frozen=True)
class PoissonSchedule:
    seed: int

    def offsets_ns(self, rate: float, count: int) -> list[int]:
        rng = Random(self.seed)
        return _sample_offsets(count, lambda: rng.expovariate(rate))


@dataclass(frozen=True)
class GammaSchedule:
    seed: int
    shape: float

    def offsets_ns(self, rate: float, count: int) -> list[int]:
        rng = Random(self.seed)
        scale = (1 / rate) / self.shape
        return _sample_offsets(count, lambda: rng.gammavariate(self.shape, scale))


class TrafficPeriod(StrictModel):
    period: Literal["base", "burst"]
    cycle_index: int = Field(ge=0)
    original_offset_ns: int = Field(ge=0)


def traffic_period(burst: BurstConfig, offset_ns: int) -> TrafficPeriod:
    """Classify the original deadline, never the rebased or delayed submission."""
    base_ns = round(burst.base_duration_seconds * 1e9)
    cycle, within = divmod(offset_ns, burst.cycle_ns)
    return TrafficPeriod(
        period="base" if within < base_ns else "burst",
        cycle_index=cycle,
        original_offset_ns=offset_ns,
    )


@dataclass(frozen=True)
class BurstySchedule:
    seed: int
    burst: BurstConfig

    def offsets_ns(self, rate: float, count: int) -> list[int]:
        # Invert cumulative intensity for a unit-rate Poisson process. Whole
        # cycles can be skipped in O(1), even when no requests land in them.
        rng = Random(self.seed)
        config = self.burst
        base_mass = config.base_rate_per_second * config.base_duration_seconds
        mass = 0.0
        offsets = []
        for index in range(count):
            if index:
                mass += rng.expovariate(1.0)
            cycle, residual = divmod(mass, config.cycle_intensity)
            if residual < base_mass:
                within = residual / config.base_rate_per_second
            else:
                within = (
                    config.base_duration_seconds
                    + (residual - base_mass) / config.burst_rate_per_second
                )
            offsets.append(int(cycle) * config.cycle_ns + round(within * 1e9))
        return offsets


def plan_arrivals(execution: ExecutionConfig, count: int) -> list[int] | None:
    """One schedule is replayed for each model's measured phase."""
    rate = execution.resolved_request_rate_per_second
    if rate is None:
        return None
    strategy: ArrivalSchedule
    if execution.burst is not None:
        strategy = BurstySchedule(execution.arrival_seed, execution.burst)
    elif execution.arrival_distribution == "gamma":
        if execution.gamma_shape is None:
            raise ValueError("gamma arrivals require gamma_shape")
        strategy = GammaSchedule(execution.arrival_seed, execution.gamma_shape)
    elif execution.arrival_distribution == "poisson":
        strategy = PoissonSchedule(execution.arrival_seed)
    else:
        strategy = DeterministicSchedule()
    if not isfinite(1_000_000_000 / rate):
        raise ValueError("request rate is too small for nanosecond scheduling")
    return strategy.offsets_ns(rate, count)


def validate_schedule(
    execution: ExecutionConfig, count: int, offsets: list[int] | None
) -> None:
    if offsets is None:
        # Older deterministic runs predate persisted schedules.
        if execution.arrival_distribution != "deterministic":
            raise ValueError("missing arrival schedule")
        return
    if execution.resolved_request_rate_per_second is None:
        raise ValueError("closed-loop execution cannot have an arrival schedule")
    if len(offsets) != count:
        raise ValueError("arrival schedule length does not match phase trial count")
    if offsets and (offsets[0] != 0 or any(a > b for a, b in pairwise(offsets))):
        raise ValueError("arrival schedule must start at zero and be nondecreasing")


def realized_scheduled_rate(offsets: Iterable[tuple[str, int | None]]) -> float | None:
    """Count scheduled intervals over their spans, never across segment boundaries."""
    segments: dict[str, list[int]] = {}
    for segment, offset in offsets:
        if offset is not None:
            segments.setdefault(segment, []).append(offset)
    span_ns = sum(max(values) - min(values) for values in segments.values())
    intervals = sum(len(values) - 1 for values in segments.values())
    return intervals * 1_000_000_000 / span_ns if span_ns else None
