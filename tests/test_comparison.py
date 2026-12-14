from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from themis import cli
from themis.comparison import (
    BenchmarkComparison,
    ComparisonPolicy,
    compare_stored_runs,
    export_comparison,
    load_comparison_policy,
)
from themis.config import BenchmarkCase, BenchmarkSpec
from themis.persistence import RunPersistence
from themis.resources import ResourceSample
from themis.runner import ModelMeasurement, TrialRecord


def benchmark(*, prompt: str = "Answer: {input}") -> BenchmarkSpec:
    return BenchmarkSpec.model_validate(
        {
            "name": "comparison-test",
            "models": ["model-a", "model-b"],
            "prompt_template": prompt,
            "generation": {
                "temperature": 0.0,
                "max_output_tokens": 8,
                "context_length": 1024,
            },
            "execution": {
                "warmup_runs": 0,
                "repetitions": 2,
                "mode": "cold",
            },
            "dataset": "/tmp/comparison.jsonl",
            "scorer": "classification",
            "resources": {"enabled": True},
        }
    )


def create_run(
    root: Path,
    run_id: str,
    *,
    latencies: tuple[int, int],
    passed: tuple[bool, bool],
    output_tokens: tuple[int, int],
    failed_trials: int = 0,
    cpu_percent: float = 10.0,
    specification: BenchmarkSpec | None = None,
) -> Path:
    spec = specification or benchmark()
    cases = [BenchmarkCase(id="case", input="question", expected="yes")]
    store = RunPersistence.create(root, spec, cases, "test", run_id=run_id)
    started = datetime(2026, 12, 15, tzinfo=UTC)
    sequence = 1
    for latency, is_correct, tokens in zip(
        latencies, passed, output_tokens, strict=True
    ):
        measurement = ModelMeasurement(
            model_name="model-a",
            case_id="case",
            repetition=sequence,
            sequence_index=sequence,
            client_concurrency=1,
            response_text="yes" if is_correct else "no",
            is_correct=is_correct,
            score=1.0 if is_correct else 0.0,
            client_duration_ns=latency,
            ttft_ns=latency // 2,
            prompt_token_count=2,
            prompt_duration_ns=1_000_000_000,
            output_token_count=tokens,
            output_duration_ns=1_000_000_000,
            raw_response={},
        )
        store.append_trial(
            TrialRecord(
                schema_version="1.0",
                model_name="model-a",
                case_id="case",
                repetition=sequence,
                sequence_index=sequence,
                client_concurrency=1,
                execution_mode="cold",
                started_at=started + timedelta(seconds=sequence),
                finished_at=started + timedelta(seconds=sequence, microseconds=1),
                status="succeeded",
                measurement=measurement,
            )
        )
        sequence += 1
    for _ in range(failed_trials):
        store.append_trial(
            TrialRecord.model_validate(
                {
                    "schema_version": "1.0",
                    "model_name": "model-a",
                    "case_id": "case",
                    "repetition": sequence,
                    "sequence_index": sequence,
                    "client_concurrency": 1,
                    "execution_mode": "cold",
                    "started_at": started + timedelta(seconds=sequence),
                    "finished_at": started
                    + timedelta(seconds=sequence, microseconds=1),
                    "status": "failed",
                    "error": {"error_type": "RuntimeError", "message": "failed"},
                }
            )
        )
        sequence += 1
    store.append_resource(
        ResourceSample(
            schema_version="1.0",
            timestamp=started,
            model_name="model-a",
            client_concurrency=1,
            system_cpu_percent=cpu_percent,
            system_ram_used_bytes=100,
            process_rss_bytes=50,
        )
    )
    return store.run_directory


def metric(comparison: BenchmarkComparison, name: str):
    return next(item for item in comparison.groups[0].metrics if item.metric == name)


def test_compare_calculates_deltas_and_preserves_unavailable_metrics(
    tmp_path: Path,
) -> None:
    baseline = create_run(
        tmp_path,
        "baseline",
        latencies=(10, 20),
        passed=(True, True),
        output_tokens=(4, 6),
    )
    candidate = create_run(
        tmp_path,
        "candidate",
        latencies=(20, 40),
        passed=(True, False),
        output_tokens=(2, 3),
        failed_trials=1,
        cpu_percent=15,
    )

    comparison = compare_stored_runs(baseline, candidate)
    repeated = compare_stored_runs(baseline, candidate)

    assert comparison.status == "informational"
    assert repeated == comparison
    assert metric(comparison, "score.pass_rate").absolute_delta == -0.5
    assert metric(comparison, "latency.median_ns").percentage_delta == 100
    assert metric(comparison, "latency.p95_ns").absolute_delta == 20
    assert metric(comparison, "ttft.median_ns").percentage_delta == 100
    assert (
        metric(comparison, "throughput.output_tokens_per_second").percentage_delta
        == -50
    )
    assert metric(comparison, "failure_rate").candidate == pytest.approx(1 / 3)
    assert (
        metric(comparison, "resources.system_cpu_percent.peak").percentage_delta == 50
    )
    assert metric(comparison, "throughput.prompt_tokens_per_second").decision == (
        "not_evaluated"
    )
    assert comparison.baseline_only_groups == []
    assert len(comparison.candidate_only_groups) == 0


def test_policy_marks_regressions_and_json_round_trips(tmp_path: Path) -> None:
    baseline = create_run(
        tmp_path,
        "baseline",
        latencies=(10, 20),
        passed=(True, True),
        output_tokens=(4, 6),
    )
    candidate = create_run(
        tmp_path,
        "candidate",
        latencies=(20, 40),
        passed=(True, False),
        output_tokens=(2, 3),
        failed_trials=1,
        cpu_percent=15,
    )
    policy = ComparisonPolicy(
        max_quality_drop=0.1,
        max_latency_increase_percent=10,
        max_throughput_drop_percent=10,
        max_failure_rate_increase=0.1,
        max_resource_increase_percent=10,
    )

    comparison = compare_stored_runs(baseline, candidate, policy)
    output = export_comparison(comparison, tmp_path / "comparison.json")
    round_trip = BenchmarkComparison.model_validate_json(output.read_text())

    assert comparison.status == "failed"
    assert metric(comparison, "score.pass_rate").decision == "violated"
    assert metric(comparison, "latency.p95_ns").decision == "violated"
    assert metric(comparison, "failure_rate").decision == "violated"
    assert round_trip == comparison


def test_missing_metrics_are_unavailable_not_zero(tmp_path: Path) -> None:
    baseline = create_run(
        tmp_path,
        "baseline",
        latencies=(10, 20),
        passed=(True, True),
        output_tokens=(4, 6),
    )
    candidate = create_run(
        tmp_path,
        "candidate",
        latencies=(10, 20),
        passed=(True, True),
        output_tokens=(4, 6),
    )
    trials = candidate / "trials.jsonl"
    contents = trials.read_text()
    contents = contents.replace('"ttft_ns":5', '"ttft_ns":null').replace(
        '"ttft_ns":10', '"ttft_ns":null'
    )
    trials.write_text(contents)

    delta = metric(compare_stored_runs(baseline, candidate), "ttft.median_ns")

    assert delta.candidate is None
    assert delta.absolute_delta is None
    assert delta.percentage_delta is None
    assert delta.decision == "unavailable"


def test_incompatible_workloads_are_rejected(tmp_path: Path) -> None:
    baseline = create_run(
        tmp_path,
        "baseline",
        latencies=(10, 20),
        passed=(True, True),
        output_tokens=(4, 6),
    )
    candidate = create_run(
        tmp_path,
        "candidate",
        latencies=(10, 20),
        passed=(True, True),
        output_tokens=(4, 6),
        specification=benchmark(prompt="Different: {input}"),
    )

    with pytest.raises(ValueError, match="prompt_template"):
        compare_stored_runs(baseline, candidate)


def test_policy_loader_is_strict(tmp_path: Path) -> None:
    path = tmp_path / "policy.yaml"
    path.write_text("max_quality_drop: 0.05\nunknown: true\n")
    with pytest.raises(ValidationError):
        load_comparison_policy(path)


def test_compare_cli_is_offline_writes_output_and_returns_policy_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    baseline = create_run(
        tmp_path,
        "baseline",
        latencies=(10, 20),
        passed=(True, True),
        output_tokens=(4, 6),
    )
    candidate = create_run(
        tmp_path,
        "candidate",
        latencies=(20, 40),
        passed=(False, False),
        output_tokens=(2, 3),
    )
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(yaml.safe_dump({"max_quality_drop": 0.1}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cli,
        "create_ollama_client",
        lambda benchmark: pytest.fail("compare contacted Ollama"),
    )

    exit_code = cli.main(
        ["compare", str(baseline), str(candidate), "--policy", str(policy_path)]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Status: failed" in captured.out
    output = tmp_path / "comparison.json"
    assert output.is_file()
    assert (
        BenchmarkComparison.model_validate_json(output.read_text()).status == "failed"
    )


def test_compare_without_policy_does_not_fail(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    baseline = create_run(
        tmp_path,
        "baseline",
        latencies=(10, 20),
        passed=(True, True),
        output_tokens=(4, 6),
    )
    candidate = create_run(
        tmp_path,
        "candidate",
        latencies=(20, 40),
        passed=(False, False),
        output_tokens=(2, 3),
    )
    monkeypatch.chdir(tmp_path)

    assert cli.main(["compare", str(baseline), str(candidate)]) == 0
    assert "Status: informational" in capsys.readouterr().out
