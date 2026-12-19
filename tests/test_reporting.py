from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pytest

from themis import persistence
from themis.config import BenchmarkCase, BenchmarkSpec, RegexScorerConfig
from themis.persistence import RunPersistence
from themis.reporting import (
    BenchmarkReport,
    export_benchmark_report,
    generate_stored_run_report,
)
from themis.runner import ErrorInformation, ModelMeasurement, TrialRecord
from themis.scoring import ScorerIdentity


def make_benchmark() -> BenchmarkSpec:
    return BenchmarkSpec.model_validate(
        {
            "name": "report-test",
            "models": ["model-a", "model-b"],
            "prompt_template": "Classify: {input}",
            "generation": {
                "temperature": 0.0,
                "max_output_tokens": 8,
                "context_length": 4096,
            },
            "execution": {
                "warmup_runs": 0,
                "repetitions": 1,
                "mode": "cold",
            },
            "dataset": "/tmp/cases.jsonl",
            "scorer": "classification",
        }
    )


def make_cases() -> list[BenchmarkCase]:
    return [BenchmarkCase(id="case-one", input="First", expected="yes")]


def make_measurement(
    model_name: str,
    *,
    client_duration_ns: int,
    prompt_token_count: int,
    prompt_duration_ns: int,
    output_token_count: int,
    output_duration_ns: int,
    is_correct: bool,
    ttft_ns: int | None = None,
) -> ModelMeasurement:
    return ModelMeasurement(
        model_name=model_name,
        case_id="case-one",
        repetition=1,
        response_text="yes",
        is_correct=is_correct,
        client_duration_ns=client_duration_ns,
        ttft_ns=ttft_ns,
        ollama_duration_ns=client_duration_ns * 10,
        load_duration_ns=client_duration_ns // 10,
        prompt_token_count=prompt_token_count,
        prompt_duration_ns=prompt_duration_ns,
        output_token_count=output_token_count,
        output_duration_ns=output_duration_ns,
        raw_response={"response": "yes"},
    )


def make_record(
    model_name: str,
    *,
    mode: Literal["cold", "warm"] = "cold",
    measurement: ModelMeasurement | None = None,
    failed: bool = False,
) -> TrialRecord:
    timestamp = datetime(2026, 12, 9, 8, 0, tzinfo=UTC)
    values: dict[str, Any] = {
        "schema_version": "1.0",
        "model_name": model_name,
        "case_id": "case-one",
        "repetition": 1,
        "execution_mode": mode,
        "started_at": timestamp,
        "finished_at": timestamp,
        "status": "failed" if failed else "succeeded",
    }
    if failed:
        values["error"] = ErrorInformation(
            error_type="RuntimeError",
            message="request failed",
        )
    else:
        values["measurement"] = measurement
    return TrialRecord.model_validate(values)


def make_store(tmp_path: Path, *, run_id: str = "report-run") -> RunPersistence:
    return RunPersistence.create(
        tmp_path,
        make_benchmark(),
        make_cases(),
        "0.12.0",
        run_id=run_id,
    )


def test_report_calculates_statistics_weighted_throughput_and_failures(
    tmp_path: Path,
) -> None:
    store = make_store(tmp_path)
    first = make_measurement(
        "model-a",
        client_duration_ns=10,
        prompt_token_count=1,
        prompt_duration_ns=1_000_000_000,
        output_token_count=4,
        output_duration_ns=2_000_000_000,
        is_correct=True,
        ttft_ns=4,
    )
    second = make_measurement(
        "model-a",
        client_duration_ns=20,
        prompt_token_count=9,
        prompt_duration_ns=3_000_000_000,
        output_token_count=6,
        output_duration_ns=3_000_000_000,
        is_correct=False,
        ttft_ns=8,
    )
    single = make_measurement(
        "model-b",
        client_duration_ns=7,
        prompt_token_count=0,
        prompt_duration_ns=0,
        output_token_count=0,
        output_duration_ns=0,
        is_correct=True,
    )
    for record in [
        make_record("model-a", measurement=first),
        make_record("model-a", measurement=second),
        make_record("model-a", failed=True),
        make_record("model-b", measurement=single),
    ]:
        store.append_trial(record)

    report = generate_stored_run_report(
        store.run_directory,
        generated_at=datetime(2026, 12, 9, 9, 0, tzinfo=UTC),
    )

    assert [(group.model_name, group.execution_mode) for group in report.groups] == [
        ("model-a", "cold"),
        ("model-b", "cold"),
    ]
    model_a = report.groups[0]
    assert model_a.total_trial_count == 3
    assert model_a.successful_trial_count == 2
    assert model_a.failed_trial_count == 1
    assert model_a.failure_rate == 1 / 3
    assert model_a.classification.correct_count == 1
    assert model_a.classification.evaluated_count == 2
    assert model_a.classification.accuracy == 0.5
    assert model_a.client_duration_ns is not None
    assert model_a.client_duration_ns.model_dump() == {
        "sample_count": 2,
        "mean": 15.0,
        "median": 15.0,
        "minimum": 10.0,
        "maximum": 20.0,
        "p50": 10.0,
        "p95": 20.0,
        "sample_variance": 50,
        "sample_standard_deviation": pytest.approx(50**0.5),
        "coefficient_of_variation": pytest.approx(50**0.5 / 15),
        "q1": 10,
        "q3": 20,
        "interquartile_range": 10,
    }
    assert model_a.ttft_ns is not None
    assert model_a.ttft_ns.model_dump() == {
        "sample_count": 2,
        "mean": 6.0,
        "median": 6.0,
        "minimum": 4.0,
        "maximum": 8.0,
        "p50": 4.0,
        "p95": 8.0,
        "sample_variance": 8,
        "sample_standard_deviation": pytest.approx(8**0.5),
        "coefficient_of_variation": pytest.approx(8**0.5 / 6),
        "q1": 4,
        "q3": 8,
        "interquartile_range": 4,
    }
    assert model_a.ollama_duration_ns is not None
    assert model_a.ollama_duration_ns.mean == 150
    assert model_a.load_duration_ns is not None
    assert model_a.load_duration_ns.mean == 1.5
    assert model_a.prompt_tokens_per_second == 2.5
    assert model_a.prompt_tokens_per_second_distribution.mean == 2
    assert model_a.output_tokens_per_second_distribution.sample_variance == 0
    assert model_a.observation_counts["ttft_ns"].missing_count == 1
    assert model_a.observation_counts["ttft_ns"].valid_count == 2
    assert BenchmarkReport.model_validate_json(report.model_dump_json()) == report
    assert model_a.output_tokens_per_second == 2.0
    assert model_a.prompt_token_count.mean == 5
    assert model_a.output_token_count.median == 5
    assert model_a.observation_counts["output_token_count"].missing_count == 1

    model_b = report.groups[1]
    assert model_b.client_duration_ns is not None
    assert model_b.client_duration_ns.sample_count == 1
    assert model_b.client_duration_ns.mean == 7
    assert model_b.client_duration_ns.median == 7
    assert model_b.client_duration_ns.p50 == 7
    assert model_b.client_duration_ns.p95 == 7
    assert model_b.prompt_tokens_per_second is None
    assert model_b.output_tokens_per_second is None
    assert model_b.ttft_ns is None
    assert model_b.output_token_count.mean == 0
    assert model_b.below_budget_sequence_indices == [1]
    assert model_b.observation_counts["ttft_ns"].missing_count == 1
    assert model_b.observation_counts["output_tokens_per_second"].valid_count == 0


def test_report_calculates_numeric_pass_rate_and_parsed_error_statistics(
    tmp_path: Path,
) -> None:
    document = make_benchmark().model_dump()
    document["scorer"] = {
        "type": "numeric_tolerance",
        "absolute_tolerance": 0.2,
        "relative_tolerance": 0.0,
    }
    benchmark = BenchmarkSpec.model_validate(document)
    store = RunPersistence.create(
        tmp_path,
        benchmark,
        [BenchmarkCase(id="case-one", input="value", expected=10.0)],
        "0.12.0",
        run_id="numeric-report",
    )

    def numeric_measurement(
        response: str,
        *,
        passed: bool,
        absolute_error: float | None,
        parse_error: str | None,
    ) -> ModelMeasurement:
        return ModelMeasurement(
            model_name="model-a",
            case_id="case-one",
            repetition=1,
            response_text=response,
            is_correct=passed,
            score=1.0 if passed else 0.0,
            scorer_identity=ScorerIdentity(name="numeric_tolerance", version="1"),
            score_details={
                "parsed_value": None if absolute_error is None else float(response),
                "expected_value": 10.0,
                "absolute_error": absolute_error,
                "effective_tolerance": None if absolute_error is None else 0.2,
                "parse_error": parse_error,
            },
            client_duration_ns=10,
            raw_response={"response": response},
        )

    records = [
        make_record(
            "model-a",
            measurement=numeric_measurement(
                "10.1", passed=True, absolute_error=0.1, parse_error=None
            ),
        ),
        make_record(
            "model-a",
            measurement=numeric_measurement(
                "10.3", passed=False, absolute_error=0.3, parse_error=None
            ),
        ),
        make_record(
            "model-a",
            measurement=numeric_measurement(
                "verbose", passed=False, absolute_error=None, parse_error="not a number"
            ),
        ),
    ]
    for record in records:
        store.append_trial(record)

    report = generate_stored_run_report(store.run_directory)
    round_trip = BenchmarkReport.model_validate_json(report.model_dump_json())
    scoring = round_trip.groups[0].scoring

    assert scoring is not None
    assert scoring.scorer_identity.name == "numeric_tolerance"
    assert scoring.passed_count == 1
    assert scoring.evaluated_count == 3
    assert scoring.pass_rate == 1 / 3
    assert scoring.parsed_response_count == 2
    assert scoring.mean_absolute_error == 0.2
    assert scoring.median_absolute_error == 0.2


def test_report_calculates_regex_pass_rate_and_timeout_count(tmp_path: Path) -> None:
    document = make_benchmark().model_dump()
    document["scorer"] = {
        "type": "regex",
        "mode": "search",
        "ignore_case": True,
        "timeout_seconds": 0.25,
        "trim_response": True,
    }
    benchmark = BenchmarkSpec.model_validate(document)
    store = RunPersistence.create(
        tmp_path,
        benchmark,
        [BenchmarkCase(id="case-one", input="value", expected="yes")],
        "0.12.0",
        run_id="regex-report",
    )

    def regex_measurement(*, passed: bool, timed_out: bool) -> ModelMeasurement:
        return ModelMeasurement(
            model_name="model-a",
            case_id="case-one",
            repetition=1,
            response_text="yes" if passed else "no",
            is_correct=passed,
            score=1.0 if passed else 0.0,
            scorer_identity=ScorerIdentity(name="regex", version="1"),
            score_details={
                "pattern": "yes",
                "mode": "search",
                "ignore_case": True,
                "timeout_seconds": 0.25,
                "trim_response": True,
                "matched_span": [0, 3] if passed else None,
                "matched_text": "yes" if passed else None,
                "timed_out": timed_out,
                "mismatch": not passed and not timed_out,
            },
            client_duration_ns=10,
            raw_response={"response": "yes" if passed else "no"},
        )

    for measurement in (
        regex_measurement(passed=True, timed_out=False),
        regex_measurement(passed=False, timed_out=False),
        regex_measurement(passed=False, timed_out=True),
    ):
        store.append_trial(make_record("model-a", measurement=measurement))

    report = generate_stored_run_report(store.run_directory)
    round_trip = BenchmarkReport.model_validate_json(report.model_dump_json())
    scoring = round_trip.groups[0].scoring

    assert scoring is not None
    assert scoring.scorer_identity.name == "regex"
    assert scoring.scorer_config == RegexScorerConfig(
        type="regex",
        mode="search",
        ignore_case=True,
        timeout_seconds=0.25,
        trim_response=True,
    )
    assert scoring.passed_count == 1
    assert scoring.evaluated_count == 3
    assert scoring.pass_rate == 1 / 3
    assert scoring.timeout_count == 1
    assert scoring.mean_absolute_error is None
    assert round_trip.groups[0].classification.accuracy == 1 / 3


def test_report_groups_by_model_and_execution_mode(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    measurement = make_measurement(
        "model-a",
        client_duration_ns=10,
        prompt_token_count=1,
        prompt_duration_ns=1,
        output_token_count=1,
        output_duration_ns=1,
        is_correct=True,
    )
    store.append_trial(make_record("model-a", measurement=measurement))
    store.append_trial(make_record("model-a", mode="warm", measurement=measurement))

    report = generate_stored_run_report(store.run_directory)

    assert [(group.model_name, group.execution_mode) for group in report.groups] == [
        ("model-a", "cold"),
        ("model-b", "cold"),
        ("model-a", "warm"),
    ]
    assert [group.total_trial_count for group in report.groups] == [1, 0, 1]
    empty_group = report.groups[1]
    assert empty_group.classification.evaluated_count == 0
    assert empty_group.classification.accuracy is None
    assert empty_group.client_duration_ns is None


@pytest.mark.parametrize("status", ["running", "completed", "failed"])
def test_report_supports_all_manifest_states(tmp_path: Path, status: str) -> None:
    store = make_store(tmp_path, run_id=f"{status}-run")
    if status == "completed":
        store.mark_completed()
    elif status == "failed":
        store.mark_failed(RuntimeError("benchmark failed"))

    report = generate_stored_run_report(store.run_directory)

    assert report.run_status == status
    assert not store.result_path.exists()
    assert all(group.total_trial_count == 0 for group in report.groups)


def test_partial_report_uses_records_and_ignores_result_json(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    measurement = make_measurement(
        "model-a",
        client_duration_ns=10,
        prompt_token_count=2,
        prompt_duration_ns=1_000_000_000,
        output_token_count=1,
        output_duration_ns=1_000_000_000,
        is_correct=True,
    )
    store.append_trial(make_record("model-a", measurement=measurement))
    store.result_path.write_text("not valid JSON", encoding="utf-8")

    report = generate_stored_run_report(store.run_directory)

    assert report.run_status == "running"
    assert report.groups[0].successful_trial_count == 1
    assert report.groups[0].classification.accuracy == 1.0


def test_stored_report_propagates_malformed_trial_line(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    store.trials_path.write_text("{\n", encoding="utf-8")

    with pytest.raises(ValueError, match="line 1"):
        generate_stored_run_report(store.run_directory)


def test_report_export_is_atomic_and_round_trips(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = make_store(tmp_path)
    report = generate_stored_run_report(
        store.run_directory,
        generated_at=datetime(2026, 12, 9, 9, 0, tzinfo=UTC),
    )
    replacements: list[Path] = []
    real_replace = persistence.os.replace

    def record_replace(source: Path, destination: Path) -> None:
        replacements.append(Path(destination))
        real_replace(source, destination)

    monkeypatch.setattr(persistence.os, "replace", record_replace)

    output_path = export_benchmark_report(report, store.run_directory)
    loaded = BenchmarkReport.model_validate_json(
        output_path.read_text(encoding="utf-8")
    )

    assert output_path == store.run_directory / "report.json"
    assert replacements == [output_path]
    assert loaded == report
    assert not list(store.run_directory.glob("*.tmp"))
