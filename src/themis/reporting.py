from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import mean, median
from typing import Literal

from pydantic import Field, field_validator, model_validator

from themis.arrivals import realized_scheduled_rate
from themis.config import (
    ArrivalDistribution,
    BenchmarkSpec,
    RequestObjectives,
    ScorerConfig,
    StrictModel,
)
from themis.correlation import SegmentCorrelations, correlate_phase
from themis.diagnostics import (
    SegmentDiagnostics,
    evaluate_diagnostics,
    render_diagnostics,
)
from themis.goodput import GoodputStatistics, measure_goodput, render_goodput
from themis.persistence import (
    RunManifest,
    atomic_write_text,
    load_resource_samples,
    load_run_manifest,
    load_trial_records,
    validate_stored_trials,
)
from themis.resources import ResourcePhaseSummary, ResourceSample, aggregate_resources
from themis.runner import (
    DistributionStatistics,
    LatencyBreakdown,
    ModelMeasurement,
    ObservationCounts,
    StreamingStatistics,
    TrafficStatistics,
    TrialRecord,
    describe_trials,
    latency_breakdown,
    streaming_statistics,
    traffic_statistics,
    trial_statistics,
)
from themis.scoring import ScorerIdentity


class ClassificationStatistics(StrictModel):
    correct_count: int = Field(ge=0)
    evaluated_count: int = Field(ge=0)
    accuracy: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def values_are_consistent(self) -> "ClassificationStatistics":
        if self.correct_count > self.evaluated_count:
            raise ValueError("correct count cannot exceed evaluated count")
        expected_accuracy = (
            self.correct_count / self.evaluated_count if self.evaluated_count else None
        )
        if self.accuracy != expected_accuracy:
            raise ValueError("classification accuracy is inconsistent with counts")
        return self


class ScoringStatistics(StrictModel):
    scorer_identity: ScorerIdentity
    scorer_config: ScorerConfig | None = None
    mean_score: float | None = None
    passed_count: int = Field(ge=0)
    evaluated_count: int = Field(ge=0)
    pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    parsed_response_count: int = Field(ge=0)
    mean_absolute_error: float | None = Field(default=None, ge=0.0)
    median_absolute_error: float | None = Field(default=None, ge=0.0)
    timeout_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def values_are_consistent(self) -> "ScoringStatistics":
        if self.passed_count > self.evaluated_count:
            raise ValueError("passed count cannot exceed evaluated count")
        if self.parsed_response_count > self.evaluated_count:
            raise ValueError("parsed response count cannot exceed evaluated count")
        if self.timeout_count > self.evaluated_count:
            raise ValueError("timeout count cannot exceed evaluated count")
        expected_rate = (
            self.passed_count / self.evaluated_count if self.evaluated_count else None
        )
        if self.pass_rate != expected_rate:
            raise ValueError("score pass rate is inconsistent with counts")
        if (self.mean_absolute_error is None) != (self.median_absolute_error is None):
            raise ValueError("absolute-error statistics must be both present or absent")
        return self


class ModelModeReport(StrictModel):
    goodput: GoodputStatistics | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    diagnostics: list[SegmentDiagnostics] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    latency_breakdown: LatencyBreakdown | None = None
    streaming: StreamingStatistics | None = None
    traffic_periods: TrafficStatistics | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    observation_counts: dict[str, ObservationCounts] = Field(default_factory=dict)
    prompt_tokens_per_second_distribution: DistributionStatistics | None = None
    output_tokens_per_second_distribution: DistributionStatistics | None = None
    model_name: str = Field(min_length=1)
    execution_mode: Literal["cold", "warm"]
    client_concurrency: int = Field(default=1, ge=1)
    total_trial_count: int = Field(ge=0)
    successful_trial_count: int = Field(ge=0)
    failed_trial_count: int = Field(ge=0)
    failure_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    classification: ClassificationStatistics
    scoring: ScoringStatistics | None = None
    prompt_token_count: DistributionStatistics | None = None
    output_token_count: DistributionStatistics | None = None
    below_budget_sequence_indices: list[int] | None = None
    client_duration_ns: DistributionStatistics | None
    ttft_ns: DistributionStatistics | None = None
    ollama_duration_ns: DistributionStatistics | None
    load_duration_ns: DistributionStatistics | None
    prompt_duration_ns: DistributionStatistics | None
    output_duration_ns: DistributionStatistics | None
    prompt_tokens_per_second: float | None = Field(default=None, ge=0.0)
    output_tokens_per_second: float | None = Field(default=None, ge=0.0)
    measured_wall_duration_ns: int | None = Field(default=None, gt=0)
    successful_requests_per_second: float | None = Field(
        default=None, ge=0, exclude_if=lambda v: v is None
    )
    completed_trials_per_second: float | None = Field(default=None, ge=0.0)
    offered_requests_per_second: float | None = Field(default=None, gt=0.0)
    arrival_distribution: ArrivalDistribution | None = None
    realized_scheduled_requests_per_second: float | None = Field(default=None, gt=0.0)
    achieved_requests_per_second: float | None = Field(default=None, ge=0.0)
    scheduling_delay_ns: DistributionStatistics | None = None
    peak_in_flight_requests: int | None = Field(default=None, ge=1)
    resource_summary: ResourcePhaseSummary | None = None
    resource_correlations: list[SegmentCorrelations] | None = None

    @model_validator(mode="after")
    def trial_counts_are_consistent(self) -> "ModelModeReport":
        if self.total_trial_count != (
            self.successful_trial_count + self.failed_trial_count
        ):
            raise ValueError("total trial count must equal successful plus failed")
        if self.classification.evaluated_count != self.successful_trial_count:
            raise ValueError("every successful classification trial must be evaluated")
        expected_failure_rate = (
            self.failed_trial_count / self.total_trial_count
            if self.total_trial_count
            else 0.0
        )
        if self.failure_rate is not None and self.failure_rate != expected_failure_rate:
            raise ValueError("failure rate is inconsistent with trial counts")
        return self


class BenchmarkReport(StrictModel):
    schema_version: Literal["1.0"]
    run_id: str = Field(min_length=1)
    run_status: Literal["running", "interrupted", "completed", "failed"]
    benchmark_name: str = Field(min_length=1)
    generated_at: datetime
    groups: list[ModelModeReport]

    @field_validator("generated_at")
    @classmethod
    def generated_at_is_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ValueError("report timestamp must be timezone-aware UTC")
        return value


def _weighted_throughput(
    measurements: list[ModelMeasurement],
    token_field: Literal["prompt_token_count", "output_token_count"],
    duration_field: Literal["prompt_duration_ns", "output_duration_ns"],
) -> float | None:
    valid = [
        measurement
        for measurement in measurements
        if getattr(measurement, duration_field) is not None
        and getattr(measurement, duration_field) > 0
        and getattr(measurement, token_field) is not None
    ]
    if not valid:
        return None
    total_tokens = sum(getattr(measurement, token_field) for measurement in valid)
    total_duration_ns = sum(
        getattr(measurement, duration_field) for measurement in valid
    )
    return total_tokens / (total_duration_ns / 1_000_000_000)


def _group_report(
    model_name: str,
    execution_mode: Literal["cold", "warm"],
    client_concurrency: int,
    records: list[TrialRecord],
    offered_requests_per_second: float | None,
    arrival_distribution: ArrivalDistribution,
    phase_samples: list[ResourceSample] | None,
    scorer_config: ScorerConfig,
    max_output_tokens: int,
    backend_name: str,
    requirements: RequestObjectives | None = None,
) -> ModelModeReport:
    successful_records = [record for record in records if record.status == "succeeded"]
    measurements = [
        record.measurement
        for record in successful_records
        if record.measurement is not None
    ]
    correct_count = sum(measurement.is_correct for measurement in measurements)
    evaluated_count = len(measurements)
    absolute_errors = [
        error
        for measurement in measurements
        if measurement.score_details is not None
        and isinstance(
            error := measurement.score_details.get("absolute_error"), int | float
        )
        and not isinstance(error, bool)
    ]
    timeout_count = sum(
        measurement.score_details is not None
        and measurement.score_details.get("timed_out") is True
        for measurement in measurements
    )
    segment_records: dict[str, list[TrialRecord]] = defaultdict(list)
    for record in records:
        segment_records[record.execution_segment_id].append(record)
    segment_spans = [
        max(record.finished_at for record in segment)
        - min(record.started_at for record in segment)
        for segment in segment_records.values()
    ]
    # Preserve the existing throughput floor, but never invent time for goodput.
    measured_wall_ns = (
        sum(max(1, int(span.total_seconds() * 1_000_000_000)) for span in segment_spans)
        if segment_spans
        else None
    )
    valid_wall_ns = measured_wall_ns if all(segment_spans) else None
    achieved_requests_per_second = (
        len(records) / (measured_wall_ns / 1_000_000_000)
        if measured_wall_ns is not None
        else None
    )
    counts, distributions = trial_statistics(measurements, records)
    # A missing count says nothing about whether this output reached its budget.
    below_budget = [
        m.sequence_index
        for m in measurements
        if m.output_token_count is not None and m.output_token_count < max_output_tokens
    ]
    for name in ("prompt_token_count", "output_token_count"):
        stats = describe_trials([getattr(m, name) for m in measurements])
        valid = stats.sample_count if stats else 0
        counts[name] = ObservationCounts(
            valid_count=valid, missing_count=len(records) - valid
        )
        distributions[name] = stats
    return ModelModeReport(
        goodput=measure_goodput(records, requirements, valid_wall_ns)
        if requirements
        else None,
        latency_breakdown=latency_breakdown(measurements, distributions, backend_name),
        streaming=streaming_statistics(measurements),
        traffic_periods=traffic_statistics(records)
        if arrival_distribution == "bursty"
        else None,
        below_budget_sequence_indices=below_budget
        if distributions["output_token_count"]
        else None,
        observation_counts=counts,
        prompt_tokens_per_second_distribution=distributions.pop(
            "prompt_tokens_per_second"
        ),
        output_tokens_per_second_distribution=distributions.pop(
            "output_tokens_per_second"
        ),
        **distributions,
        model_name=model_name,
        execution_mode=execution_mode,
        client_concurrency=client_concurrency,
        total_trial_count=len(records),
        successful_trial_count=len(successful_records),
        failed_trial_count=sum(record.status == "failed" for record in records),
        failure_rate=(
            sum(record.status == "failed" for record in records) / len(records)
            if records
            else 0.0
        ),
        classification=ClassificationStatistics(
            correct_count=correct_count,
            evaluated_count=evaluated_count,
            accuracy=(correct_count / evaluated_count if evaluated_count else None),
        ),
        scoring=(
            ScoringStatistics(
                scorer_identity=measurements[0].scorer_identity,
                scorer_config=scorer_config,
                mean_score=mean(
                    measurement.score
                    for measurement in measurements
                    if measurement.score is not None
                )
                if any(measurement.score is not None for measurement in measurements)
                else None,
                passed_count=correct_count,
                evaluated_count=evaluated_count,
                pass_rate=(
                    correct_count / evaluated_count if evaluated_count else None
                ),
                parsed_response_count=len(absolute_errors),
                mean_absolute_error=(
                    mean(absolute_errors) if absolute_errors else None
                ),
                median_absolute_error=(
                    median(absolute_errors) if absolute_errors else None
                ),
                timeout_count=timeout_count,
            )
            if measurements
            else None
        ),
        prompt_tokens_per_second=_weighted_throughput(
            measurements,
            "prompt_token_count",
            "prompt_duration_ns",
        ),
        output_tokens_per_second=_weighted_throughput(
            measurements,
            "output_token_count",
            "output_duration_ns",
        ),
        measured_wall_duration_ns=measured_wall_ns,
        successful_requests_per_second=len(successful_records)
        * 1_000_000_000
        / valid_wall_ns
        if valid_wall_ns
        else None,
        completed_trials_per_second=achieved_requests_per_second,
        offered_requests_per_second=offered_requests_per_second,
        arrival_distribution=arrival_distribution
        if offered_requests_per_second is not None
        else None,
        realized_scheduled_requests_per_second=realized_scheduled_rate(
            (record.execution_segment_id, record.scheduled_offset_ns)
            for record in records
        ),
        achieved_requests_per_second=achieved_requests_per_second,
        peak_in_flight_requests=(
            _peak_in_flight(records)
            if offered_requests_per_second is not None and records
            else None
        ),
        resource_summary=aggregate_resources(phase_samples)[0]
        if phase_samples
        else None,
        resource_correlations=correlate_phase(
            [
                r
                for r in records
                if r.request_rate_per_second == offered_requests_per_second
            ],
            phase_samples,
        )
        if phase_samples is not None and records
        else None,
    )


def _peak_in_flight(records: list[TrialRecord]) -> int:
    events = [
        event
        for record in records
        for event in ((record.started_at, 1), (record.finished_at, -1))
    ]
    # Starts sort before finishes at the same instant so a zero-duration trial
    # still represents one in-flight request.
    events.sort(key=lambda event: (event[0], -event[1]))
    active = 0
    peak = 0
    for _, delta in events:
        active += delta
        peak = max(peak, active)
    return peak


def build_model_groups(
    benchmark: BenchmarkSpec,
    records: list[TrialRecord],
    resource_samples: list[ResourceSample] | None = None,
    *,
    diagnostics: bool = True,
) -> list[ModelModeReport]:
    """Summarize one configuration, including phases with no records yet."""
    rate = benchmark.execution.resolved_request_rate_per_second
    samples_by_phase: dict[tuple[str, int], list[ResourceSample]] = defaultdict(list)
    for sample in resource_samples or []:
        if sample.request_rate_per_second == rate:
            samples_by_phase[sample.model_name, sample.client_concurrency].append(
                sample
            )
    grouped: dict[tuple[str, str, int], list[TrialRecord]] = defaultdict(list)
    configured_mode = benchmark.execution.mode
    levels = benchmark.execution.resolved_client_concurrency_levels
    for model_name in benchmark.models:
        for client_concurrency in levels:
            grouped[(model_name, configured_mode, client_concurrency)]
    for record in sorted(records, key=lambda item: item.sequence_index):
        record_concurrency = record.client_concurrency
        if record_concurrency is None:
            record_concurrency = levels[0]
        grouped[(record.model_name, record.execution_mode, record_concurrency)].append(
            record
        )

    reports = []
    for (
        model_name,
        execution_mode,
        client_concurrency,
    ), group_records in grouped.items():
        samples = samples_by_phase.get((model_name, client_concurrency), [])
        # Samples have no mode tag: only the manifest's mode is compatible.
        if execution_mode != configured_mode:
            samples = []
        reports.append(
            _group_report(
                model_name,
                execution_mode,
                client_concurrency,
                group_records,
                rate,
                benchmark.execution.arrival_distribution,
                samples if samples or benchmark.resources.enabled else None,
                benchmark.scorer,
                benchmark.generation.max_output_tokens,
                benchmark.backend.type,
                benchmark.objectives.request if benchmark.objectives else None,
            )
        )
        if diagnostics:
            reports[-1].diagnostics = evaluate_diagnostics(
                benchmark, group_records, samples
            )
    return reports


def build_benchmark_report(
    manifest: RunManifest,
    records: list[TrialRecord],
    resource_samples: list[ResourceSample] | None = None,
    *,
    generated_at: datetime | None = None,
    diagnostics: bool = True,
) -> BenchmarkReport:
    if manifest.traffic_periods is not None:
        validate_stored_trials(manifest, records, resource_samples or [])
    return BenchmarkReport(
        schema_version="1.0",
        run_id=manifest.run_id,
        run_status=manifest.status,
        benchmark_name=manifest.benchmark_spec.name,
        generated_at=generated_at or datetime.now(UTC),
        groups=build_model_groups(
            manifest.benchmark_spec, records, resource_samples, diagnostics=diagnostics
        ),
    )


def generate_stored_run_report(
    run_directory: Path,
    *,
    generated_at: datetime | None = None,
    diagnostics: bool = True,
) -> BenchmarkReport:
    manifest = load_run_manifest(run_directory / "manifest.json")
    records = load_trial_records(run_directory / "trials.jsonl")
    resource_samples = load_resource_samples(run_directory / "resources.jsonl")
    return build_benchmark_report(
        manifest,
        records,
        resource_samples,
        generated_at=generated_at,
        diagnostics=diagnostics,
    )


def export_benchmark_report(
    report: BenchmarkReport,
    run_directory: Path,
) -> Path:
    output_path = run_directory / "report.json"
    atomic_write_text(output_path, report.model_dump_json(indent=2))
    return output_path


def _format_duration(value_ns: float | None) -> str:
    if value_ns is None:
        return "n/a"
    return f"{value_ns / 1_000_000:.2f} ms"


def _format_rate(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f} tok/s"


def _format_trial_rate(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f} trials/s"


def render_resource_correlations(group: ModelModeReport) -> list[str]:
    lines = []
    for segment in group.resource_correlations or []:
        period = f", {segment.traffic_period}" if segment.traffic_period else ""
        lines.append(
            f"    Pearson r ({segment.scope}, {segment.execution_segment_id}{period}): "
            f"{segment.sampled_trial_count}/{segment.trial_count} trials sampled; "
            "descriptive only, not causal (pairs, coverage)"
        )
        for metric in segment.metrics:
            device = f"GPU {metric.device_id} " if metric.device_id is not None else ""
            values = []
            for label, estimate in (
                ("latency", metric.client_duration_ns),
                ("TTFT", metric.ttft_ns),
                ("prompt tok/s", metric.prompt_tokens_per_second),
                ("output tok/s", metric.output_tokens_per_second),
                ("delay", metric.scheduling_delay_ns),
            ):
                r = estimate.coefficient
                value = "n/a" if r is None else f"{r:.3f}"
                values.append(
                    f"{label}={value} ({estimate.paired_count}, {estimate.coverage:.0%})"
                )
            lines.append(f"      {device}{metric.resource}: " + ", ".join(values))
    return lines


def render_latency_breakdown(group: ModelModeReport) -> list[str]:
    stats = group.latency_breakdown
    # Older exports lack the paired differences but retain the raw distributions.
    lines = ["    latency breakdown: median / p95 (valid samples)"]
    for label, metric in (
        ("scheduling delay", group.scheduling_delay_ns),
        ("request latency", group.client_duration_ns),
        (
            "scheduled to completion (reconstructed)",
            stats.scheduled_to_completion_ns if stats else None,
        ),
        ("backend total", group.ollama_duration_ns),
        ("backend loading", group.load_duration_ns),
        ("backend prefill", group.prompt_duration_ns),
        ("backend decoding", group.output_duration_ns),
        ("backend unattributed", stats.backend_unattributed_ns if stats else None),
        ("client minus backend", stats.client_minus_backend_ns if stats else None),
    ):
        value = (
            f"{_format_duration(metric.median)} / {_format_duration(metric.p95)} ({metric.sample_count})"
            if metric
            else "n/a (0)"
        )
        lines.append(f"      {label}: {value}")
    if stats and stats.inconsistencies:
        lines.append(
            f"      inconsistent timing relationships: {len(stats.inconsistencies)} (see report.json)"
        )
    return lines


def render_streaming(stats: StreamingStatistics) -> list[str]:
    duration = stats.streaming_duration_ns
    gaps = stats.inter_chunk_latency_ns
    tpot = stats.estimated_tpot_ns
    return [
        (
            f"    content chunks: median {stats.chunk_count.median:g} "
            f"({stats.chunk_count.sample_count} streams), "
            f"stream duration median {_format_duration(duration.median if duration else None)}"
        ),
        (
            f"    inter-chunk latency ({gaps.sample_count if gaps else 0} gaps): "
            f"median {_format_duration(gaps.median if gaps else None)}, "
            f"p95 {_format_duration(gaps.p95 if gaps else None)}, "
            f"max {_format_duration(gaps.maximum if gaps else None)}"
        ),
        (
            f"    estimated TPOT ({tpot.sample_count if tpot else 0} streams): "
            f"median {_format_duration(tpot.median if tpot else None)}"
        ),
    ]


def render_traffic_periods(periods: TrafficStatistics) -> list[str]:
    lines = []
    for name, stats in (("base", periods.base), ("burst", periods.burst)):
        if stats is None:
            lines.append(f"    {name}: n/a")
            continue
        timings = []
        for label, distribution in (
            ("latency", stats.client_duration_ns),
            ("TTFT", stats.ttft_ns),
            ("delay", stats.scheduling_delay_ns),
        ):
            values = (
                f"{_format_duration(distribution.median)}/{_format_duration(distribution.p95)}"
                if distribution
                else "n/a"
            )
            timings.append(f"{label} median/p95={values}")
        lines.append(
            f"    {name}: {stats.total_trial_count} trials, "
            f"failure rate={stats.failure_rate:.1%}, " + ", ".join(timings)
        )
    return lines


def render_benchmark_report(report: BenchmarkReport) -> str:
    """Render a concise, human-readable comparison of a stored benchmark run."""
    lines = [
        f"Benchmark: {report.benchmark_name}",
        f"Run: {report.run_id} ({report.run_status})",
    ]
    if not report.groups:
        lines.append("No configured model groups.")
        return "\n".join(lines)

    for group in report.groups:
        accuracy = (
            "n/a"
            if group.classification.accuracy is None
            else f"{group.classification.accuracy:.1%}"
        )
        ttft = group.ttft_ns
        resources = group.resource_summary
        scoring = group.scoring
        schedule = (
            f"{group.arrival_distribution} scheduled "
            f"{_format_trial_rate(group.realized_scheduled_requests_per_second)}, "
            if group.arrival_distribution
            else ""
        )
        gpu_lines = []
        if resources is not None:
            gpu_lines = [
                (
                    f"  GPU {device.device_id} ({device.name}): utilization mean "
                    f"{device.utilization_percent.mean:.1f}%, peak "
                    f"{device.utilization_percent.peak:.1f}%; VRAM used mean "
                    f"{device.vram_used_bytes.mean / 1_048_576:.1f} MiB, peak "
                    f"{device.vram_used_bytes.peak / 1_048_576:.1f} MiB; total "
                    f"{device.vram_total_bytes.peak / 1_048_576:.1f} MiB"
                )
                for device in resources.gpu_devices
            ]
        lines.extend(
            [
                "",
                (
                    f"{group.model_name} [{group.execution_mode}] "
                    f"client concurrency={group.client_concurrency}"
                ),
                (
                    "  trials: "
                    f"{group.total_trial_count} total, "
                    f"{group.successful_trial_count} succeeded, "
                    f"{group.failed_trial_count} failed"
                ),
                (
                    "  failure rate: "
                    + (
                        "n/a"
                        if group.failure_rate is None
                        else f"{group.failure_rate:.1%}"
                    )
                ),
                (
                    "  accuracy: "
                    f"{group.classification.correct_count}/"
                    f"{group.classification.evaluated_count} ({accuracy})"
                ),
                (
                    "  scoring: "
                    + (
                        "n/a"
                        if scoring is None
                        else (
                            f"{scoring.scorer_identity.name}, pass rate "
                            f"{scoring.pass_rate:.1%}; "
                            "absolute error mean "
                            + (
                                "n/a"
                                if scoring.mean_absolute_error is None
                                else f"{scoring.mean_absolute_error:g}"
                            )
                            + ", median "
                            + (
                                "n/a"
                                if scoring.median_absolute_error is None
                                else f"{scoring.median_absolute_error:g}"
                            )
                            + f"; timeouts {scoring.timeout_count}"
                        )
                    )
                ),
                (
                    "  TTFT: "
                    f"median {_format_duration(ttft.median if ttft else None)}, "
                    f"p95 {_format_duration(ttft.p95 if ttft else None)}"
                ),
                (
                    "  measured wall: "
                    f"{_format_duration(group.measured_wall_duration_ns)}, "
                    "completed throughput "
                    f"{_format_trial_rate(group.completed_trials_per_second)}"
                ),
                (
                    "  request rate: offered "
                    f"{_format_trial_rate(group.offered_requests_per_second)}, "
                    f"{schedule}achieved "
                    f"{_format_trial_rate(group.achieved_requests_per_second)}, "
                    f"peak in-flight {group.peak_in_flight_requests or 'n/a'}"
                ),
                (
                    "  weighted throughput: "
                    f"prompt {_format_rate(group.prompt_tokens_per_second)}, "
                    f"output {_format_rate(group.output_tokens_per_second)}"
                ),
                (
                    "  host resources: "
                    + (
                        "n/a"
                        if resources is None
                        else (
                            f"CPU mean {resources.system_cpu_percent.mean:.1f}%, "
                            f"peak {resources.system_cpu_percent.peak:.1f}%; "
                            "RAM mean "
                            f"{resources.system_ram_used_bytes.mean / 1_048_576:.1f} MiB, "
                            "peak "
                            f"{resources.system_ram_used_bytes.peak / 1_048_576:.1f} MiB; "
                            "Themis RSS mean "
                            f"{resources.process_rss_bytes.mean / 1_048_576:.1f} MiB, "
                            "peak "
                            f"{resources.process_rss_bytes.peak / 1_048_576:.1f} MiB"
                        )
                    )
                ),
            ]
        )
        lines.extend(render_goodput(group.goodput))
        lines.extend(render_latency_breakdown(group))
        lines.extend(render_resource_correlations(group))
        lines.extend(render_diagnostics(group.diagnostics))
        if group.streaming is not None:
            lines.extend(render_streaming(group.streaming))
        if group.traffic_periods is not None:
            lines.extend(render_traffic_periods(group.traffic_periods))
        lines.extend(gpu_lines)
        for name, counts in group.observation_counts.items():
            field = f"{name}_distribution" if name.endswith("_per_second") else name
            stats = getattr(group, field)
            line = (
                f"  {name}: {counts.valid_count} valid, {counts.missing_count} missing"
            )
            if stats is not None:
                for label, value in (
                    ("mean", stats.mean),
                    ("variance", stats.sample_variance),
                    ("SD", stats.sample_standard_deviation),
                    ("CV", stats.coefficient_of_variation),
                    ("Q1", stats.q1),
                    ("Q3", stats.q3),
                    ("IQR", stats.interquartile_range),
                ):
                    line += f"; {label} " + ("n/a" if value is None else f"{value:g}")
            lines.append(line)
    return "\n".join(lines)
