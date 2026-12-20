import json
import math
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, field_validator

from themis.config import ScorerConfig, StrictModel
from themis.persistence import atomic_write_text, load_run_manifest
from themis.reporting import ModelModeReport, generate_stored_run_report


class ComparisonPolicy(StrictModel):
    max_quality_drop: float | None = Field(default=None, ge=0.0)
    max_latency_increase_percent: float | None = Field(default=None, ge=0.0)
    max_throughput_drop_percent: float | None = Field(default=None, ge=0.0)
    max_failure_rate_increase: float | None = Field(default=None, ge=0.0)
    max_resource_increase_percent: float | None = Field(default=None, ge=0.0)

    @field_validator("*")
    @classmethod
    def thresholds_are_finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("comparison policy thresholds must be finite")
        return value


class ComparisonGroupIdentity(StrictModel):
    model_name: str = Field(min_length=1)
    backend_type: str = Field(min_length=1)
    scorer: str = Field(min_length=1)
    execution_mode: Literal["cold", "warm"]
    client_concurrency: int = Field(ge=1)
    request_rate_per_second: float | None = Field(default=None, gt=0.0)


class MetricDelta(StrictModel):
    metric: str = Field(min_length=1)
    baseline: float | None
    candidate: float | None
    absolute_delta: float | None
    percentage_delta: float | None
    threshold: float | None = None
    decision: Literal["passed", "violated", "unavailable", "not_evaluated"]


class GroupComparison(StrictModel):
    identity: ComparisonGroupIdentity
    metrics: list[MetricDelta]
    status: Literal["passed", "failed", "informational"]


class BenchmarkComparison(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    baseline_run_id: str = Field(min_length=1)
    candidate_run_id: str = Field(min_length=1)
    policy: ComparisonPolicy | None = None
    groups: list[GroupComparison]
    baseline_only_groups: list[ComparisonGroupIdentity]
    candidate_only_groups: list[ComparisonGroupIdentity]
    status: Literal["passed", "failed", "informational"]


def load_comparison_policy(path: Path) -> ComparisonPolicy:
    with path.open(encoding="utf-8") as file:
        document = yaml.safe_load(file)
    return ComparisonPolicy.model_validate(document)


def _scorer_key(config: ScorerConfig) -> str:
    if isinstance(config, str):
        return config
    return json.dumps(
        config.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    )


def _identity(
    group: ModelModeReport,
    backend_type: str,
    scorer_config: ScorerConfig,
    request_rate_per_second: float | None,
) -> ComparisonGroupIdentity:
    return ComparisonGroupIdentity(
        model_name=group.model_name,
        backend_type=backend_type,
        scorer=_scorer_key(scorer_config),
        execution_mode=group.execution_mode,
        client_concurrency=group.client_concurrency,
        request_rate_per_second=request_rate_per_second,
    )


def _identity_key(
    identity: ComparisonGroupIdentity,
) -> tuple[str, str, str, str, int, float]:
    return (
        identity.model_name,
        identity.backend_type,
        identity.scorer,
        identity.execution_mode,
        identity.client_concurrency,
        identity.request_rate_per_second or 0.0,
    )


def _validate_compatibility(
    baseline_directory: Path, candidate_directory: Path
) -> None:
    baseline = load_run_manifest(baseline_directory / "manifest.json")
    candidate = load_run_manifest(candidate_directory / "manifest.json")
    differences = []
    for field in ("prompt_template", "generation", "response_mode"):
        if getattr(baseline.benchmark_spec, field) != getattr(
            candidate.benchmark_spec, field
        ):
            differences.append(field)
    if baseline.dataset != candidate.dataset:
        differences.append("dataset")
    if differences:
        raise ValueError(
            "benchmark runs are incompatible: " + ", ".join(sorted(differences))
        )


def _metric_values(group: ModelModeReport) -> dict[str, float | None]:
    scoring = group.scoring
    client = group.client_duration_ns
    ttft = group.ttft_ns
    values: dict[str, float | None] = {
        "score.mean": scoring.mean_score if scoring is not None else None,
        "score.pass_rate": scoring.pass_rate if scoring is not None else None,
        "latency.median_ns": client.median if client is not None else None,
        "latency.p95_ns": client.p95 if client is not None else None,
        "ttft.median_ns": ttft.median if ttft is not None else None,
        "ttft.p95_ns": ttft.p95 if ttft is not None else None,
        "throughput.prompt_tokens_per_second": group.prompt_tokens_per_second,
        "throughput.output_tokens_per_second": group.output_tokens_per_second,
        "throughput.completed_trials_per_second": group.completed_trials_per_second,
        "throughput.achieved_requests_per_second": group.achieved_requests_per_second,
        "failure_rate": group.failure_rate if group.total_trial_count else None,
    }
    resources = group.resource_summary
    if resources is not None:
        for name in (
            "system_cpu_percent",
            "system_ram_used_bytes",
            "process_rss_bytes",
        ):
            metric = getattr(resources, name)
            values[f"resources.{name}.mean"] = metric.mean
            values[f"resources.{name}.peak"] = metric.peak
        for device in sorted(resources.gpu_devices, key=lambda item: item.device_id):
            for name in (
                "utilization_percent",
                "vram_used_bytes",
                "vram_total_bytes",
            ):
                metric = getattr(device, name)
                prefix = f"resources.gpu.{device.device_id}.{name}"
                values[f"{prefix}.mean"] = metric.mean
                values[f"{prefix}.peak"] = metric.peak
    return values


def _threshold(metric: str, policy: ComparisonPolicy) -> tuple[float | None, str]:
    if metric.startswith("score."):
        return policy.max_quality_drop, "drop_absolute"
    if metric.startswith(("latency.", "ttft.")):
        return policy.max_latency_increase_percent, "increase_percent"
    if metric.startswith("throughput."):
        return policy.max_throughput_drop_percent, "drop_percent"
    if metric == "failure_rate":
        return policy.max_failure_rate_increase, "increase_absolute"
    if metric.startswith("resources."):
        return policy.max_resource_increase_percent, "increase_percent"
    return None, "none"


def _delta(
    metric: str,
    baseline: float | None,
    candidate: float | None,
    policy: ComparisonPolicy | None,
) -> MetricDelta:
    if baseline is None or candidate is None:
        return MetricDelta(
            metric=metric,
            baseline=baseline,
            candidate=candidate,
            absolute_delta=None,
            percentage_delta=None,
            decision="unavailable",
        )
    absolute_delta = candidate - baseline
    percentage_delta = absolute_delta / abs(baseline) * 100 if baseline != 0 else None
    if policy is None:
        decision = "not_evaluated"
        threshold = None
    else:
        threshold, rule = _threshold(metric, policy)
        if threshold is None:
            decision = "not_evaluated"
        elif rule == "drop_absolute":
            decision = "violated" if baseline - candidate > threshold else "passed"
        elif rule == "increase_absolute":
            decision = "violated" if absolute_delta > threshold else "passed"
        elif percentage_delta is None:
            decision = "unavailable"
        elif rule == "drop_percent":
            decision = "violated" if -percentage_delta > threshold else "passed"
        else:
            decision = "violated" if percentage_delta > threshold else "passed"
    return MetricDelta(
        metric=metric,
        baseline=baseline,
        candidate=candidate,
        absolute_delta=absolute_delta,
        percentage_delta=percentage_delta,
        threshold=threshold,
        decision=decision,
    )


def compare_stored_runs(
    baseline_directory: Path,
    candidate_directory: Path,
    policy: ComparisonPolicy | None = None,
) -> BenchmarkComparison:
    _validate_compatibility(baseline_directory, candidate_directory)
    baseline_manifest = load_run_manifest(baseline_directory / "manifest.json")
    candidate_manifest = load_run_manifest(candidate_directory / "manifest.json")
    baseline_report = generate_stored_run_report(baseline_directory)
    candidate_report = generate_stored_run_report(candidate_directory)

    def indexed(
        report: list[ModelModeReport],
        backend: str,
        scorer: ScorerConfig,
        rate: float | None,
    ):
        return {
            _identity_key(identity): (identity, group)
            for group in report
            if (identity := _identity(group, backend, scorer, rate))
        }

    baseline_groups = indexed(
        baseline_report.groups,
        baseline_manifest.benchmark_spec.backend.type,
        baseline_manifest.benchmark_spec.scorer,
        baseline_manifest.benchmark_spec.execution.resolved_request_rate_per_second,
    )
    candidate_groups = indexed(
        candidate_report.groups,
        candidate_manifest.benchmark_spec.backend.type,
        candidate_manifest.benchmark_spec.scorer,
        candidate_manifest.benchmark_spec.execution.resolved_request_rate_per_second,
    )
    shared_keys = sorted(baseline_groups.keys() & candidate_groups.keys())
    groups = []
    for key in shared_keys:
        identity, baseline_group = baseline_groups[key]
        _, candidate_group = candidate_groups[key]
        baseline_values = _metric_values(baseline_group)
        candidate_values = _metric_values(candidate_group)
        metrics = [
            _delta(name, baseline_values.get(name), candidate_values.get(name), policy)
            for name in sorted(baseline_values.keys() | candidate_values.keys())
        ]
        status = (
            "failed"
            if any(metric.decision == "violated" for metric in metrics)
            else "passed"
            if policy is not None
            else "informational"
        )
        groups.append(
            GroupComparison(identity=identity, metrics=metrics, status=status)
        )

    baseline_only = [
        baseline_groups[key][0]
        for key in sorted(baseline_groups.keys() - candidate_groups.keys())
    ]
    candidate_only = [
        candidate_groups[key][0]
        for key in sorted(candidate_groups.keys() - baseline_groups.keys())
    ]
    status = (
        "failed"
        if any(group.status == "failed" for group in groups)
        else "passed"
        if policy is not None
        else "informational"
    )
    return BenchmarkComparison(
        baseline_run_id=baseline_manifest.run_id,
        candidate_run_id=candidate_manifest.run_id,
        policy=policy,
        groups=groups,
        baseline_only_groups=baseline_only,
        candidate_only_groups=candidate_only,
        status=status,
    )


def export_comparison(
    comparison: BenchmarkComparison,
    output_path: Path = Path("comparison.json"),
) -> Path:
    atomic_write_text(output_path, comparison.model_dump_json(indent=2))
    return output_path


def render_comparison(comparison: BenchmarkComparison) -> str:
    lines = [
        f"Baseline: {comparison.baseline_run_id}",
        f"Candidate: {comparison.candidate_run_id}",
        f"Status: {comparison.status}",
    ]
    for group in comparison.groups:
        lines.append(
            f"\n{group.identity.model_name} [{group.identity.execution_mode}] "
            f"concurrency={group.identity.client_concurrency} ({group.status})"
        )
        for metric in group.metrics:
            baseline = "n/a" if metric.baseline is None else f"{metric.baseline:g}"
            candidate = "n/a" if metric.candidate is None else f"{metric.candidate:g}"
            delta = (
                "n/a"
                if metric.absolute_delta is None
                else f"{metric.absolute_delta:+g}"
            )
            percent = (
                "n/a"
                if metric.percentage_delta is None
                else f"{metric.percentage_delta:+.2f}%"
            )
            lines.append(
                f"  {metric.metric}: {baseline} -> {candidate}; "
                f"delta {delta} ({percent}); {metric.decision}"
            )
    if comparison.baseline_only_groups or comparison.candidate_only_groups:
        lines.append(
            "\nUnmatched groups: "
            f"{len(comparison.baseline_only_groups)} baseline-only, "
            f"{len(comparison.candidate_only_groups)} candidate-only"
        )
    return "\n".join(lines)
