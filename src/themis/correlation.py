"""Descriptive associations between trial measurements and benchmark-host samples."""

from bisect import bisect_left
from collections import defaultdict
from math import isfinite
from statistics import StatisticsError, correlation, mean
from typing import Literal

from pydantic import Field

from themis.config import StrictModel
from themis.resources import ResourceSample
from themis.runner import TrialRecord

_HOST_FIELDS = ("system_cpu_percent", "system_ram_used_bytes", "process_rss_bytes")
_GPU_FIELDS = ("utilization_percent", "vram_used_bytes")


class PearsonEstimate(StrictModel):
    coefficient: float | None = Field(ge=-1, le=1)
    paired_count: int = Field(ge=0)
    coverage: float = Field(ge=0, le=1)


class ResourceCorrelations(StrictModel):
    resource: Literal[
        "system_cpu_percent",
        "system_ram_used_bytes",
        "process_rss_bytes",
        "utilization_percent",
        "vram_used_bytes",
    ]
    device_id: str | None = None
    device_name: str | None = None
    client_duration_ns: PearsonEstimate
    ttft_ns: PearsonEstimate
    prompt_tokens_per_second: PearsonEstimate
    output_tokens_per_second: PearsonEstimate
    scheduling_delay_ns: PearsonEstimate


class SegmentCorrelations(StrictModel):
    scope: Literal["benchmark_host"] = "benchmark_host"
    execution_segment_id: str
    traffic_period: Literal["base", "burst"] | None
    trial_count: int = Field(gt=0)
    sampled_trial_count: int = Field(ge=0)
    metrics: list[ResourceCorrelations]


def _pearson(
    resources: list[float | None], performance: list[float | None]
) -> PearsonEstimate:
    pairs = [
        (x, y)
        for x, y in zip(resources, performance, strict=True)
        if x is not None and y is not None
    ]
    coefficient = None
    if len(pairs) >= 2:
        x, y = zip(*pairs)
        if min(x) != max(x) and min(y) != max(y):
            try:
                # Floating point roundoff can put a perfect fit just beyond ±1.
                value = correlation(x, y)
                if isfinite(value):
                    coefficient = max(-1.0, min(1.0, value))
            except StatisticsError:  # Indistinguishable at float precision.
                pass
    return PearsonEstimate(
        coefficient=coefficient,
        paired_count=len(pairs),
        coverage=len(pairs) / len(resources),
    )


def _segment_correlations(
    records: list[TrialRecord], samples: list[ResourceSample]
) -> SegmentCorrelations:
    first = records[0]
    # A GPU can disappear between samples; never fill missing readings with zero.
    devices = sorted(
        {(gpu.device_id, gpu.name) for s in samples for gpu in s.gpu_devices}
    )
    keys = [(name, None, None) for name in _HOST_FIELDS] + [
        (name, device_id, device_name)
        for device_id, device_name in devices
        for name in _GPU_FIELDS
    ]
    timestamps = [s.timestamp for s in samples]
    resource_values = {key: [] for key in keys}
    sampled = 0
    for record in records:
        # Half-open windows prevent a boundary sample entering adjacent trials.
        start = bisect_left(timestamps, record.started_at)
        end = bisect_left(timestamps, record.finished_at)
        sampled += end > start
        readings = defaultdict(list)
        for sample in samples[start:end]:
            for name in _HOST_FIELDS:
                readings[name, None, None].append(getattr(sample, name))
            for gpu in sample.gpu_devices:
                for name in _GPU_FIELDS:
                    readings[name, gpu.device_id, gpu.name].append(getattr(gpu, name))
        for key, series in resource_values.items():
            series.append(mean(readings[key]) if key in readings else None)

    performance = {
        name: [getattr(r.measurement, name) if r.measurement else None for r in records]
        for name in (
            "client_duration_ns",
            "ttft_ns",
            "prompt_tokens_per_second",
            "output_tokens_per_second",
        )
    }
    performance["scheduling_delay_ns"] = [r.scheduling_delay_ns for r in records]
    return SegmentCorrelations(
        execution_segment_id=first.execution_segment_id,
        traffic_period=first.traffic_period.period if first.traffic_period else None,
        trial_count=len(records),
        sampled_trial_count=sampled,
        metrics=[
            ResourceCorrelations(
                resource=name,
                device_id=device_id,
                device_name=device_name,
                **{
                    metric: _pearson(series, values)
                    for metric, values in performance.items()
                },
            )
            for (name, device_id, device_name), series in resource_values.items()
        ],
    )


def correlate_phase(
    records: list[TrialRecord], samples: list[ResourceSample]
) -> list[SegmentCorrelations]:
    """One configuration and load phase; never pool across execution segments."""
    if not records:
        return []
    first = records[0]
    phase = (
        first.model_name,
        first.client_concurrency or 1,
        first.request_rate_per_second,
    )
    groups = defaultdict(list)
    for record in records:
        if (
            record.execution_mode != first.execution_mode
            or (
                record.model_name,
                record.client_concurrency or 1,
                record.request_rate_per_second,
            )
            != phase
        ):
            raise ValueError("resource correlation requires a single load phase")
        period = record.traffic_period.period if record.traffic_period else None
        groups[record.execution_segment_id, period].append(record)
    by_segment = defaultdict(list)
    for sample in sorted(samples, key=lambda s: s.timestamp):
        if (
            sample.model_name,
            sample.client_concurrency,
            sample.request_rate_per_second,
        ) == phase:
            by_segment[sample.execution_segment_id].append(sample)
    return [
        _segment_correlations(trials, by_segment[segment])
        for (segment, _), trials in groups.items()
    ]
