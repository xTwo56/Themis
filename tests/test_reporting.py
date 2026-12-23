from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import ValidationError

from themis import persistence
from themis.config import (
    BenchmarkCase,
    BenchmarkSpec,
    Objectives,
    RegexScorerConfig,
    RequestObjectives,
)
from themis.persistence import RunPersistence
from themis.reporting import (
    BenchmarkReport,
    export_benchmark_report,
    generate_stored_run_report,
    render_benchmark_report,
)
from themis.runner import (
    ErrorInformation,
    ModelMeasurement,
    StreamTiming,
    TrialRecord,
    aggregate_performance,
)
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


def test_latency_uses_paired_trials_and_preserves_inconsistencies(
    tmp_path: Path,
) -> None:
    store = make_store(tmp_path)
    measurements = []
    # Request, backend total, load, prefill, decoding. The second pair
    # has an exact zero residual. The third lacks a component.
    timings = [
        (110, 100, 20, 10, 40),
        (150, 50, 0, 10, 40),
        (200, 170, None, 20, 80),
        (90, 100, 20, 60, 35),
    ]
    for index, (request, total, load, prefill, decode) in enumerate(timings, 1):
        measurement = ModelMeasurement(
            model_name="model-a",
            case_id="case-one",
            repetition=1,
            sequence_index=index,
            response_text="yes",
            raw_response={},
            is_correct=True,
            client_duration_ns=request,
            ollama_duration_ns=total,
            load_duration_ns=load,
            prompt_duration_ns=prefill,
            output_duration_ns=decode,
        )
        measurements.append(measurement)
        store.append_trial(
            TrialRecord(
                schema_version="1.0",
                model_name="model-a",
                case_id="case-one",
                repetition=1,
                sequence_index=index,
                status="succeeded",
                execution_mode="cold",
                started_at=store.manifest.started_at,
                finished_at=store.manifest.started_at,
                measurement=measurement,
            )
        )

    report = generate_stored_run_report(store.run_directory)
    stats = report.groups[0].latency_breakdown
    assert stats == aggregate_performance(measurements)[0].latency_breakdown
    assert stats.scheduling_delay_ns is stats.scheduled_to_completion_ns is None
    assert stats.request_latency_ns.sample_count == 4
    assert stats.backend_total_ns.median == 100
    assert stats.backend_load_ns.sample_count == 3
    assert stats.backend_prefill_ns.median == 15
    assert stats.backend_decoding_ns.p95 == 80
    assert stats.backend_unattributed_ns.model_dump() == {
        "sample_count": 2,
        "median": 15,
        "p95": 30,
    }
    assert stats.client_minus_backend_ns.model_dump() == {
        "sample_count": 3,
        "median": 30,
        "p95": 100,
    }
    assert [
        (i.sequence_index, i.relationship, i.difference_ns)
        for i in stats.inconsistencies
    ] == [(4, "backend_exceeds_request", -10), (4, "components_exceed_backend", -15)]
    assert report.groups[1].latency_breakdown.request_latency_ns is None
    assert "inconsistent timing relationships: 2" in render_benchmark_report(report)
    assert BenchmarkReport.model_validate_json(report.model_dump_json()) == report


def test_invalid_differences_are_null_not_zero(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    measurement = make_measurement(
        "model-a",
        client_duration_ns=10,  # The fixture sets the backend total to 100.
        ttft_ns=11,
        prompt_token_count=1,
        prompt_duration_ns=50,
        output_token_count=2,
        output_duration_ns=60,
        is_correct=True,
    )
    store.append_trial(make_record("model-a", measurement=measurement))
    report = generate_stored_run_report(store.run_directory)
    restored = BenchmarkReport.model_validate_json(report.model_dump_json())
    stats = restored.groups[0].latency_breakdown
    assert stats.backend_unattributed_ns is None
    assert stats.client_minus_backend_ns is None
    assert {i.relationship: i.difference_ns for i in stats.inconsistencies} == {
        "ttft_exceeds_request": -1,
        "backend_exceeds_request": -90,
        "components_exceed_backend": -11,
    }
    assert restored.groups[0].ttft_ns.median == 11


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


@pytest.mark.parametrize("limit", [0, -1, True, "5", float("inf"), float("nan")])
def test_invalid_request_thresholds(limit: object) -> None:
    for field in RequestObjectives.model_fields:
        if field.startswith("max_"):
            with pytest.raises(ValidationError):
                RequestObjectives.model_validate({field: limit})


def test_stored_goodput_uses_segment_spans_and_paired_evidence(tmp_path: Path) -> None:
    benchmark = make_benchmark()
    benchmark.objectives = Objectives.model_validate(
        {
            "request": {
                "max_request_latency_ms": 10,
                "max_scheduled_to_completion_ms": 12,
                "max_ttft_ms": 2,
                "max_estimated_tpot_ms": 4,
                "require_correct": True,
            }
        }
    )
    store = RunPersistence.create(tmp_path, benchmark, make_cases(), "offline")
    start = datetime.now(UTC)
    for index, (begin, end) in enumerate([(0, 2), (1, 4), (90, 91)]):
        segment = "initial" if index < 2 else "resume"
        common = {
            "model_name": "model-a",
            "case_id": "case-one",
            "repetition": 1,
            "sequence_index": index + 1,
            "execution_segment_id": segment,
            "request_rate_per_second": 1.0,
            "scheduled_offset_ns": 0,
            "scheduling_delay_ns": 2_000_000,
        }
        scale = index + 1
        measurement = ModelMeasurement(
            **common,
            response_text="yes",
            raw_response={},
            client_duration_ns=scale * 10_000_000,
            is_correct=index == 0,
            ttft_ns=scale * 2_000_000,
            output_token_count=3,
            stream_timing=StreamTiming(
                chunk_arrival_offsets_ns=[scale * 2_000_000, scale * 10_000_000],
                chunk_count=2,
                streaming_duration_ns=scale * 8_000_000,
                estimated_tpot_ns=scale * 4_000_000,
            ),
        )
        store.append_trial(
            TrialRecord(
                **common,
                schema_version="1.0",
                execution_mode="cold",
                started_at=start + timedelta(seconds=begin),
                finished_at=start + timedelta(seconds=end),
                status="succeeded",
                measurement=measurement,
            )
        )
    report = generate_stored_run_report(store.run_directory, diagnostics=False)
    stats = report.groups[0].goodput
    assert (stats.qualifying_count, stats.violating_count) == (1, 2)
    assert stats.violation_counts == dict.fromkeys(
        [
            "request_latency",
            "scheduled_to_completion",
            "ttft",
            "estimated_tpot",
            "correctness",
        ],
        2,
    )
    assert stats.requests_per_second == 1 / 5
    assert report.groups[1].goodput.requests_per_second is None
    assert "goodput: 0.2 requests/s" in render_benchmark_report(report)


def test_missing_evidence_and_failures(tmp_path: Path) -> None:
    benchmark = make_benchmark()
    benchmark.objectives = Objectives.model_validate(
        {
            "request": {
                "max_ttft_ms": 5,
                "max_estimated_tpot_ms": 2,
                "max_scheduled_to_completion_ms": 10,
                "require_correct": True,
            }
        }
    )
    store = RunPersistence.create(tmp_path, benchmark, make_cases(), "offline")
    for correct in [False, None, True]:
        measurement = (
            None
            if correct is None
            else make_measurement(
                "model-a",
                client_duration_ns=100,
                prompt_token_count=1,
                prompt_duration_ns=1,
                output_token_count=1,
                output_duration_ns=1,
                is_correct=correct,
            )
        )
        record = make_record("model-a", measurement=measurement, failed=correct is None)
        record.finished_at += timedelta(seconds=1)
        store.append_trial(record)
        report = generate_stored_run_report(store.run_directory)
        stats = report.groups[0].goodput
        assert stats.requests_per_second == (None if correct else 0)
    assert (stats.violating_count, stats.failed_count, stats.unevaluable_count) == (
        1,
        1,
        1,
    )
    assert stats.unavailable_counts == {
        "ttft": 2,
        "estimated_tpot": 2,
        "scheduled_to_completion": 2,
    }
    assert "goodput: unavailable" in render_benchmark_report(report)


def test_goodput_is_opt_in_and_phase_local() -> None:
    from themis.reporting import build_model_groups

    benchmark = make_benchmark()
    assert "goodput" not in build_model_groups(benchmark, [])[0].model_dump()
    benchmark.objectives = Objectives(request=RequestObjectives(require_correct=True))
    records = []
    for mode, concurrency, seconds in [("cold", 1, 0), ("warm", 1, 2), ("cold", 2, 4)]:
        measurement = make_measurement(
            "model-a",
            client_duration_ns=100,
            prompt_token_count=1,
            prompt_duration_ns=1,
            output_token_count=1,
            output_duration_ns=1,
            is_correct=True,
        )
        record = make_record("model-a", mode=mode, measurement=measurement)
        measurement.client_concurrency = record.client_concurrency = concurrency
        record.finished_at += timedelta(seconds=seconds)
        records.append(record)
    groups = build_model_groups(benchmark, records)
    assert {
        (g.execution_mode, g.client_concurrency): g.goodput.requests_per_second
        for g in groups
        if g.model_name == "model-a"
    } == {("cold", 1): None, ("warm", 1): 0.5, ("cold", 2): 0.25}
