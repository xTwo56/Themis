"""Post-run, descriptive rules over one persisted model and load phase."""

from bisect import bisect_left
from collections import defaultdict
from operator import attrgetter
from statistics import median
from typing import Literal

from themis.config import BenchmarkSpec, StrictModel
from themis.resources import ResourceSample
from themis.runner import ModelMeasurement, TrialRecord, describe_trials

MIN_TRIALS = 5
WINDOW_SIZE = 5


class DiagnosticCheck(StrictModel):
    rule: Literal[
        "dominant_latency",
        "scheduling_pressure",
        "irregular_streaming",
        "high_utilization",
        "sustained_degradation",
    ]
    status: Literal["observed", "not_observed", "insufficient", "incompatible"]
    evidence: dict[str, int | float | str]
    limitation: str
    suspected_bottleneck: str | None = None


class SegmentDiagnostics(StrictModel):
    execution_segment_id: str
    traffic_period: Literal["base", "burst"] | None
    cycle_index: int | None
    trial_count: int
    incompatible_trial_count: int
    checks: list[DiagnosticCheck]


def _dominance(measurements: list[ModelMeasurement], backend: str) -> DiagnosticCheck:
    check = DiagnosticCheck(
        rule="dominant_latency",
        status="insufficient",
        evidence={"valid_trials": 0},
        limitation="Requires five complete, consistent Ollama requests. Shares are not causal.",
    )
    if backend != "ollama":
        check.status = "incompatible"
        return check
    shares = defaultdict(list)
    invalid = 0
    for item in measurements:
        total = item.ollama_duration_ns
        load, prefill, decode = (
            item.load_duration_ns,
            item.prompt_duration_ns,
            item.output_duration_ns,
        )
        if total is None or load is None or prefill is None or decode is None:
            continue
        if total > item.client_duration_ns or load + prefill + decode > total:
            invalid += 1
            continue
        # These partition request latency; TTFT and stream duration overlap it.
        for name, duration in (
            ("loading", load),
            ("prefill", prefill),
            ("decoding", decode),
            ("unattributed_backend", total - load - prefill - decode),
            ("client_minus_backend", item.client_duration_ns - total),
        ):
            shares[name].append(duration / item.client_duration_ns)
    count = len(shares["loading"])
    check.evidence.update(
        valid_trials=count,
        inconsistent_trials=invalid,
        missing_trials=len(measurements) - count - invalid,
    )
    if count >= MIN_TRIALS:
        component = max(shares, key=lambda name: median(shares[name]))
        share = median(shares[component])
        check.evidence.update(component=component, median_request_share=share)
        check.status = "observed" if share >= 0.60 else "not_observed"
    elif invalid and not count:
        check.status = "incompatible"
    return check


def _resources(
    records: list[TrialRecord], samples: list[ResourceSample]
) -> list[DiagnosticCheck]:
    # Merge trial intervals so concurrent requests cannot multiply evidence.
    windows = []
    for trial in records:
        if windows and trial.started_at <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(windows[-1][1], trial.finished_at))
        else:
            windows.append((trial.started_at, trial.finished_at))
    series = {("cpu_percent", "", ""): {}}
    timestamp = attrgetter("timestamp")
    for start, finish in windows:
        left = bisect_left(samples, start, key=timestamp)
        right = bisect_left(samples, finish, lo=left, key=timestamp)
        for sample in samples[left:right]:
            series["cpu_percent", "", ""][sample.timestamp] = sample.system_cpu_percent
            for gpu in sample.gpu_devices:
                for metric, value in (
                    ("gpu_percent", gpu.utilization_percent),
                    ("vram_percent", 100 * gpu.vram_used_bytes / gpu.vram_total_bytes),
                ):
                    series.setdefault((metric, gpu.device_id, gpu.name), {})[
                        sample.timestamp
                    ] = value
    checks = []
    for (metric, device_id, device_name), readings in sorted(series.items()):
        check = DiagnosticCheck(
            rule="high_utilization",
            status="insufficient",
            evidence={
                "scope": "benchmark_host",
                "metric": metric,
                "samples": len(readings),
            },
            limitation="Requires five distinct sample times. Host use does not establish an inference bottleneck.",
        )
        if device_id:
            check.evidence.update(device_id=device_id, device_name=device_name)
        if len(readings) >= 5:
            value = median(readings.values())
            check.evidence["median_percent"] = value
            check.status = "observed" if value >= 90 else "not_observed"
        checks.append(check)
    return checks


def _degradation(records: list[TrialRecord]) -> DiagnosticCheck:
    check = DiagnosticCheck(
        rule="sustained_degradation",
        status="insufficient",
        evidence={"window_size": WINDOW_SIZE, "trials": len(records)},
        limitation="Requires three consecutive five-trial windows. Workload mix and response lengths can change.",
    )
    # Do not bridge failures or compare windows with indistinguishable start times.
    for start in range(0, len(records) - 3 * WINDOW_SIZE + 1, WINDOW_SIZE):
        block = records[start : start + 3 * WINDOW_SIZE]
        if any(r.measurement is None for r in block):
            continue
        if any(
            block[i - 1].started_at == block[i].started_at
            for i in (WINDOW_SIZE, 2 * WINDOW_SIZE)
        ):
            continue
        baseline, middle, last = [
            median(r.measurement.client_duration_ns for r in block[i : i + WINDOW_SIZE])
            for i in range(0, len(block), WINDOW_SIZE)
        ]
        check.status = "not_observed"
        if min(middle, last) >= baseline * 1.5:
            check.status = "observed"
            check.evidence.update(
                first_sequence_index=block[0].sequence_index,
                baseline_median_ns=baseline,
                middle_median_ns=middle,
                last_median_ns=last,
            )
            break
    return check


def _scheduling(records: list[TrialRecord]) -> DiagnosticCheck:
    delays = [
        r.scheduling_delay_ns for r in records if r.scheduling_delay_ns is not None
    ]
    check = DiagnosticCheck(
        rule="scheduling_pressure",
        status="insufficient" if delays else "incompatible",
        evidence={"scheduled_trials": len(delays)},
        limitation="Requires five scheduled submissions. Delay does not locate a server queue.",
    )
    if len(delays) >= MIN_TRIALS:
        delay = median(delays)
        check.evidence["median_delay_ns"] = delay
        check.status = "observed" if delay >= 50_000_000 else "not_observed"
        if check.status == "observed":
            check.suspected_bottleneck = (
                "Client dispatch may be constrained; the cause is unmeasured."
            )
    return check


def _streaming(measurements: list[ModelMeasurement], mode: str) -> DiagnosticCheck:
    streams = [
        m.stream_timing
        for m in measurements
        if m.stream_timing is not None and m.stream_timing.chunk_count >= 2
    ]
    gaps = [gap for stream in streams for gap in stream.inter_chunk_latencies_ns]
    check = DiagnosticCheck(
        rule="irregular_streaming",
        status="insufficient",
        evidence={"streams": len(streams), "gaps": len(gaps)},
        limitation="Requires three completed streams and 20 gaps. Chunks may batch tokens.",
    )
    if mode != "streaming":
        check.status = "incompatible"
    elif len(streams) >= 3 and len(gaps) >= 20:
        stats = describe_trials(gaps)
        check.evidence.update(median_gap_ns=stats.median, p95_gap_ns=stats.p95)
        check.status = (
            "observed"
            if stats.p95 >= max(100_000_000, 3 * stats.median)
            else "not_observed"
        )
    return check


def evaluate_diagnostics(
    benchmark: BenchmarkSpec, records: list[TrialRecord], samples: list[ResourceSample]
) -> list[SegmentDiagnostics]:
    """Evaluate one report group, isolating even repeated burst periods."""
    if not records:
        return []
    model = records[0].model_name
    concurrency = records[0].client_concurrency or 1
    execution = benchmark.execution
    rate = execution.resolved_request_rate_per_second
    segments = defaultdict(list)
    for record in records:
        period = record.traffic_period
        segments[
            record.execution_segment_id,
            period.period if period else None,
            period.cycle_index if period else None,
        ].append(record)
    resource_segments = defaultdict(list)
    for sample in sorted(samples, key=lambda s: s.timestamp):
        if (
            sample.model_name,
            sample.client_concurrency,
            sample.request_rate_per_second,
        ) == (model, concurrency, rate):
            resource_segments[sample.execution_segment_id].append(sample)

    result = []
    for (segment, period, cycle), trials in segments.items():
        ordered = sorted(trials, key=lambda r: (r.started_at, r.sequence_index))
        compatible = [
            r
            for r in ordered
            if r.model_name == model
            and model in benchmark.models
            and r.execution_mode == execution.mode
            and r.request_rate_per_second == rate
            and (r.client_concurrency or 1) == concurrency
            and concurrency in execution.resolved_client_concurrency_levels
            and (period is not None) == (execution.burst is not None)
        ]
        checks = []
        if len(compatible) == len(trials):
            measurements = [r.measurement for r in ordered if r.measurement is not None]
            checks = [
                _dominance(measurements, benchmark.backend.type),
                _scheduling(ordered),
                _streaming(measurements, benchmark.response_mode),
                *_resources(ordered, resource_segments[segment]),
                _degradation(ordered),
            ]
        result.append(
            SegmentDiagnostics(
                execution_segment_id=segment,
                traffic_period=period,
                cycle_index=cycle,
                trial_count=len(trials),
                incompatible_trial_count=len(trials) - len(compatible),
                checks=checks,
            )
        )
    return result


def render_diagnostics(segments: list[SegmentDiagnostics] | None) -> list[str]:
    if segments is None:
        return []
    if not segments:
        return ["    Diagnostics: insufficient evidence (no trials)"]
    lines = []
    for segment in segments:
        label = segment.execution_segment_id
        if segment.traffic_period:
            label += f", {segment.traffic_period} cycle {segment.cycle_index}"
        lines.append(f"    Diagnostics ({label}, {segment.trial_count} trials):")
        if segment.incompatible_trial_count:
            lines.append(
                f"      skipped: {segment.incompatible_trial_count} incompatible trials"
            )
            continue
        for check in segment.checks:
            if check.status != "observed":
                continue
            evidence = ", ".join(f"{k}={v}" for k, v in check.evidence.items())
            lines.append(f"      Observed {check.rule}: {evidence}. {check.limitation}")
            if check.suspected_bottleneck:
                lines.append(f"      Hypothesis: {check.suspected_bottleneck}")
        for status in ("not_observed", "insufficient", "incompatible"):
            names = [
                c.rule
                + (":" + str(c.evidence["metric"]) if "metric" in c.evidence else "")
                for c in segment.checks
                if c.status == status
            ]
            if names:
                lines.append(f"      {status}: " + ", ".join(names))
    return lines
