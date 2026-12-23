from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from themis.config import (
    BenchmarkDataset,
    CandidateBenchmarkSpec,
    Objectives,
    SweepSelection,
)
from themis.persistence import RunPersistence, dataset_fingerprint
from themis.planning import candidate_id
from themis.runner import ErrorInformation, ModelMeasurement, TrialRecord
from themis.sweep_manifest import CandidateRun, SweepManifest
from themis.sweep_reporting import (
    SweepReport,
    generate_stored_sweep_report,
    render_sweep_report,
    write_sweep_report,
)

DATA = BenchmarkDataset.model_validate(
    [{"id": "one", "input": "ok?", "expected": "yes"}]
)
START = datetime(2026, 1, 1, tzinfo=UTC)


def candidate(
    root: Path,
    name: str,
    *,
    concurrency: int = 1,
    rate: float | None = None,
    request_ms: int = 100,
    wall_ms: int = 2400,
    successes: int = 24,
    temperature: float = 0,
    pending: bool = False,
    model: str = "test",
    backend: str = "ollama",
    objectives: dict | None = None,
    arrival: str = "deterministic",
    budget: int = 8,
    version: str = "offline",
) -> CandidateRun:
    spec = CandidateBenchmarkSpec.model_validate(
        {
            "name": "offline",
            "models": [model],
            "prompt_template": "{input}",
            "generation": {
                "temperature": temperature,
                "context_length": 512,
                "max_output_tokens": budget,
            },
            "execution": {
                "warmup_runs": 1,
                "repetitions": 24,
                "client_concurrency": concurrency,
                "request_rate_per_second": rate,
                "arrival_distribution": arrival,
            },
            "backend": {
                "type": backend,
                **(
                    {"base_url": "http://localhost:9999"} if backend != "ollama" else {}
                ),
            },
            "dataset": "data.jsonl",
            "scorer": "classification",
            "objectives": objectives or {"request": {"require_correct": True}},
        }
    )
    result = CandidateRun(
        candidate_id=candidate_id(spec, dataset_fingerprint(DATA)),
        benchmark=spec,
        parameters={
            "client_concurrency": concurrency,
            **({"request_rate_per_second": rate} if rate else {}),
        },
        measured_trial_count=24,
        run_id=name,
        status="pending" if pending else "completed",
    )
    if pending:
        return result
    store = RunPersistence.create(
        root, spec, DATA.root, version, run_id=name, started_at=START
    )
    offsets = store.manifest.arrival_offsets_ns
    rows = []
    for i in range(24):
        elapsed = timedelta(milliseconds=(wall_ms - request_ms) * i / 23)
        offset = offsets[i] if offsets else None
        common = {
            "sequence_index": i + 1,
            "repetition": i + 1,
            "model_name": model,
            "case_id": "one",
            "client_concurrency": concurrency,
            "request_rate_per_second": rate,
            "scheduled_offset_ns": offset,
            "scheduling_delay_ns": max(0, round(elapsed.total_seconds() * 1e9) - offset)
            if offset is not None
            else None,
        }
        ok = i < successes
        row = TrialRecord(
            **common,
            schema_version="1.0",
            execution_mode="warm",
            started_at=START + elapsed,
            finished_at=START + elapsed + timedelta(milliseconds=request_ms),
            status="succeeded" if ok else "failed",
            measurement=ModelMeasurement(
                **common,
                client_duration_ns=request_ms * 1_000_000,
                response_text="yes" if i else "no",
                is_correct=bool(i),
                raw_response={},
            )
            if ok
            else None,
            error=None
            if ok
            else ErrorInformation(error_type="Timeout", message="timeout"),
        )
        rows.append(row.model_dump_json())
    store.trials_path.write_text("\n".join(rows) + "\n")
    store.mark_completed(START + timedelta(milliseconds=wall_ms))
    return result


def sweep(
    root: Path, *runs: CandidateRun, selection: SweepSelection | None = None
) -> SweepReport:
    manifest = SweepManifest(
        schema_version="1.0",
        sweep_id="offline",
        status="running" if any(r.status == "pending" for r in runs) else "completed",
        dataset=DATA,
        candidates=list(runs),
        selection=selection,
    )
    (root / "sweep.json").write_text(manifest.model_dump_json())
    return write_sweep_report(root)


def test_rate_plateau_uses_scheduled_tail_and_regenerates_offline(
    tmp_path: Path,
) -> None:
    report = sweep(
        tmp_path,
        candidate(tmp_path, "high", rate=20),
        candidate(tmp_path, "low", rate=10),
    )
    assert [c.run_id for c in report.candidates] == ["high", "low"]
    (series,) = report.saturation
    assert series.fixed_client_concurrency == 1
    assert series.latency_metric == "scheduled_to_completion_p95_ns"
    assert [p.load for p in series.points] == [10, 20]
    low, high = series.points
    assert high.realized_scheduled_requests_per_second == 20
    assert high.request_p95_ns == low.request_p95_ns == 100_000_000
    assert high.scheduling_delay_p95_ns == 1_100_000_000
    assert high.scheduled_to_completion_p95_ns == 1_200_000_000
    assert high.goodput_requests_per_second == pytest.approx(23 / 2.4)
    (interval,) = series.intervals
    assert interval.status == series.status == "potential_saturation"
    assert interval.possible_constraint == "client_concurrency"
    assert interval.latency_ratio == 12
    assert "10 to 20: potential saturation" in render_sweep_report(report)
    before = (tmp_path / "report.json").read_bytes()
    (tmp_path / "high" / "report.json").write_text("stale")
    assert write_sweep_report(tmp_path) == report
    assert (tmp_path / "report.json").read_bytes() == before
    assert SweepReport.model_validate_json(before) == report
    assert generate_stored_sweep_report(tmp_path, diagnostics=False).saturation is None


def test_closed_loop_uses_successes_and_keeps_each_interval(tmp_path: Path) -> None:
    report = sweep(
        tmp_path,
        candidate(
            tmp_path, "two", concurrency=2, request_ms=125, wall_ms=2000, successes=20
        ),
        candidate(tmp_path, "four", concurrency=4, request_ms=150, wall_ms=1500),
        candidate(tmp_path, "one"),
    )
    (series,) = report.saturation
    assert series.latency_metric == "request_p95_ns"
    assert [p.load for p in series.points] == [1, 2, 4]
    assert report.candidates[0].groups[0].achieved_requests_per_second == 12
    middle = series.points[1]
    assert middle.successful_requests_per_second == 10
    assert middle.failure_rate == pytest.approx(4 / 24)
    first, second = series.intervals
    assert first.throughput_ratio == 1
    assert first.latency_ratio == 1.25
    assert first.possible_constraint == "inference_server"
    assert second.status == "not_observed"


@pytest.mark.parametrize(
    ("request_ms", "wall_ms"), [(100, 2400), (150, 1800), (150, 3000)]
)
def test_both_signals_required(tmp_path: Path, request_ms: int, wall_ms: int) -> None:
    report = sweep(
        tmp_path,
        candidate(tmp_path, "low"),
        candidate(
            tmp_path, "high", concurrency=2, request_ms=request_ms, wall_ms=wall_ms
        ),
    )
    assert report.saturation[0].status == "not_observed"


@pytest.mark.parametrize("pending", [True, False])
def test_unusable_middle_point_breaks_curve(tmp_path: Path, pending: bool) -> None:
    report = sweep(
        tmp_path,
        candidate(tmp_path, "low"),
        candidate(tmp_path, "middle", concurrency=2, successes=19, pending=pending),
        candidate(tmp_path, "high", concurrency=4, request_ms=200),
    )
    (series,) = report.saturation
    assert series.status == "insufficient"
    assert len(series.intervals) == 2
    assert all(i.status == "insufficient" for i in series.intervals)
    assert ("pending" if pending else "20 successful") in series.points[
        1
    ].exclusion_reason


def test_only_identical_non_load_settings_compared(tmp_path: Path) -> None:
    report = sweep(
        tmp_path,
        candidate(tmp_path, "base", rate=10),
        candidate(tmp_path, "temp", rate=20, temperature=0.5),
        candidate(tmp_path, "cap", rate=20, concurrency=2),
        candidate(tmp_path, "model", rate=20, model="other"),
        candidate(tmp_path, "backend", rate=20, backend="openai_compatible"),
        candidate(tmp_path, "closed", concurrency=2),
    )
    assert len(report.saturation) == 6
    assert all(
        s.status == "insufficient" and not s.intervals for s in report.saturation
    )
    assert "two comparable load levels" in render_sweep_report(report)


def test_short_rate_step_and_unconfirmed_arrivals(tmp_path: Path) -> None:
    report = sweep(
        tmp_path,
        candidate(tmp_path, "low", rate=10),
        candidate(tmp_path, "close", rate=11),
        candidate(tmp_path, "coincident", rate=1e12),
    )
    (curve,) = report.saturation
    assert curve.status == "insufficient"
    assert curve.intervals[0].reason == "load step below 20%"
    assert curve.points[-1].realized_scheduled_requests_per_second is None
    assert "unconfirmed" in curve.intervals[1].reason


def test_dispatch_pressure_below_client_cap(tmp_path: Path) -> None:
    report = sweep(
        tmp_path,
        candidate(tmp_path, "low", rate=10, concurrency=4),
        candidate(tmp_path, "high", rate=20, concurrency=4, request_ms=200),
    )
    (curve,) = report.saturation
    # The client never reaches the cap, but the scheduled tail includes long delays.
    assert curve.intervals[0].possible_constraint == "dispatch"


def test_non_load_sweep_skips_analysis(tmp_path: Path) -> None:
    runs = [candidate(tmp_path, str(i), temperature=i) for i in range(2)]
    for i, run in enumerate(runs):
        run.parameters = {"temperature": i}
    report = sweep(tmp_path, *runs)
    assert not report.saturation
    assert "Saturation analysis" not in render_sweep_report(report)


def test_rate_plateau_with_growing_request_tail_and_no_delay(tmp_path: Path) -> None:
    report = sweep(
        tmp_path,
        candidate(tmp_path, "low", rate=10, concurrency=32),
        candidate(tmp_path, "high", rate=20, concurrency=32, request_ms=1250),
    )
    (curve,) = report.saturation
    assert curve.points[1].scheduling_delay_p95_ns == 0
    assert curve.intervals[0].possible_constraint == "inference_server"


def test_capacity_separates_slo_pass_from_successful_rate_attainment(
    tmp_path: Path,
) -> None:
    objectives = {
        "request": {"require_correct": True},
        "aggregate": {
            "max_p95_request_latency_ms": 100,
            "max_p95_scheduled_to_completion_ms": 200,
            "max_failure_rate": 0.1,
            "min_goodput_rps": 4,
            "min_pass_rate": 0.95,
        },
    }
    report = sweep(
        tmp_path,
        candidate(tmp_path, "high", rate=10, successes=22, objectives=objectives),
        candidate(tmp_path, "low", rate=5, wall_ms=4800, objectives=objectives),
    )
    (analysis,) = report.capacity
    assert analysis.highest_slo_pass_load == 10
    assert analysis.highest_passing_load == analysis.provisional_capacity_load == 5
    assert analysis.next_failing_load == 10
    assert analysis.status == "provisional"
    low, high = analysis.points
    assert low.goodput_requests_per_second == pytest.approx(23 / 4.8)
    assert low.aggregate_checks["max_p95_request_latency_ms"].observed == 100
    assert high.rate_attainment.observed == pytest.approx(22 / 24)
    assert high.rate_attainment.status == "failed"
    assert report.candidates[0].groups[0].achieved_requests_per_second == 10
    rendered = render_sweep_report(report)
    assert "highest verified pass=5" in rendered
    assert "next higher failure=10" in rendered
    assert "minimum 95%" in rendered
    assert SweepReport.model_validate_json(report.model_dump_json()) == report
    assert generate_stored_sweep_report(tmp_path) == report
    assert generate_stored_sweep_report(tmp_path, diagnostics=False).capacity is None


def test_capacity_uses_realized_arrivals_and_keeps_missing_rates_unknown(
    tmp_path: Path,
) -> None:
    objectives = {"aggregate": {"max_failure_rate": 0}}
    report = sweep(
        tmp_path,
        candidate(
            tmp_path, "random", rate=10, arrival="poisson", objectives=objectives
        ),
        candidate(tmp_path, "coincident", rate=1e12, objectives=objectives),
    )
    first, second = report.capacity
    (random,) = first.points
    assert random.realized_scheduled_requests_per_second != 10
    assert random.rate_attainment.observed == pytest.approx(
        random.successful_requests_per_second
        / random.realized_scheduled_requests_per_second
    )
    assert second.points[0].rate_attainment.status == "unavailable"
    assert second.highest_passing_load is None
    assert second.highest_slo_pass_load == 1e12


@pytest.mark.parametrize(
    ("times", "expected", "highest", "failure"),
    [
        ([100, 120, 130], "provisional", 2, 3),
        ([100, 130, 110, 150], "non_monotonic", 3, 4),
        ([130, 140], "no_pass", None, None),
        ([100, 110], "upper_bound_unobserved", 2, None),
        ([100], "insufficient", 1, None),
    ],
)
def test_closed_loop_capacity_only_brackets_monotonic_tested_loads(
    tmp_path: Path,
    times: list[int],
    expected: str,
    highest: int | None,
    failure: int | None,
) -> None:
    report = sweep(
        tmp_path,
        *[
            candidate(
                tmp_path,
                str(n),
                concurrency=n,
                request_ms=ms,
                objectives={"aggregate": {"max_p95_request_latency_ms": 120}},
            )
            for n, ms in reversed(list(enumerate(times, 1)))
        ],
    )
    (curve,) = report.capacity
    assert curve.status == expected
    assert curve.highest_passing_load == highest
    assert curve.next_failing_load == failure
    assert curve.provisional_capacity_load == (
        highest if expected == "provisional" else None
    )
    assert all(
        p.rate_attainment is None and p.goodput_requests_per_second is None
        for p in curve.points
    )


@pytest.mark.parametrize("pending", [True, False])
def test_capacity_never_interpolates_across_unverified_points(
    tmp_path: Path, pending: bool
) -> None:
    limits = {"aggregate": {"max_p95_request_latency_ms": 120}}
    report = sweep(
        tmp_path,
        candidate(tmp_path, "one", objectives=limits),
        candidate(
            tmp_path,
            "two",
            concurrency=2,
            successes=19,
            pending=pending,
            objectives=limits,
        ),
        candidate(tmp_path, "three", concurrency=3, request_ms=150, objectives=limits),
    )
    (curve,) = report.capacity
    assert curve.status == "insufficient"
    assert curve.points[1].status == "unavailable"
    assert curve.highest_passing_load == 1 and curve.next_failing_load == 3
    assert curve.provisional_capacity_load is None


def test_capacity_missing_metrics_and_distinct_requirements(tmp_path: Path) -> None:
    report = sweep(
        tmp_path,
        candidate(tmp_path, "no-aggregate"),
        candidate(
            tmp_path,
            "missing",
            concurrency=2,
            objectives={
                "aggregate": {
                    "max_p95_ttft_ms": 10,
                    "max_p95_estimated_tpot_ms": 1,
                    "max_p95_scheduled_to_completion_ms": 5,
                }
            },
        ),
        candidate(
            tmp_path,
            "failed",
            concurrency=3,
            objectives={"aggregate": {"min_pass_rate": 1, "max_p95_ttft_ms": 10}},
        ),
    )
    unconfigured, missing, failed = report.capacity
    assert unconfigured.status == "no_aggregate_objectives"
    assert all(c.highest_passing_load is None for c in report.capacity)
    assert all(
        c.status == "unavailable" for c in missing.points[0].aggregate_checks.values()
    )
    assert failed.points[0].status == "failed"


@pytest.mark.parametrize(
    "aggregate",
    [
        {},
        {"max_failure_rate": 1.01},
        {"min_pass_rate": -1},
        {"max_p95_ttft_ms": 0},
        {"max_p95_request_latency_ms": float("nan")},
        {"min_goodput_rps": 1},
    ],
)
def test_invalid_aggregate_objectives(aggregate: dict) -> None:
    with pytest.raises(ValidationError):
        Objectives.model_validate({"aggregate": aggregate})


def test_pareto_tradeoffs_ties_exclusions_and_witnesses(tmp_path: Path) -> None:
    selection = SweepSelection.model_validate(
        {
            "constraints": {"max_failure_rate": 0},
            "objectives": [
                {"metric": "p95_request_latency_ms", "direction": "minimize"},
                {"metric": "successful_rps", "direction": "maximize"},
                {"metric": "goodput_rps", "direction": "maximize"},
            ],
        }
    )
    report = sweep(
        tmp_path,
        candidate(tmp_path, "fast", temperature=0, request_ms=50),
        candidate(tmp_path, "slow", temperature=0.1, request_ms=100),
        candidate(tmp_path, "busy", temperature=0.2, request_ms=60, wall_ms=1800),
        candidate(tmp_path, "tie", temperature=0.3, request_ms=50),
        candidate(
            tmp_path, "lower-throughput", temperature=0.4, request_ms=50, wall_ms=3000
        ),
        candidate(
            tmp_path,
            "failed-limit",
            temperature=0.5,
            successes=23,
            request_ms=10,
            wall_ms=1000,
        ),
        candidate(tmp_path, "pending", temperature=0.6, pending=True),
        selection=selection,
    )
    points = report.pareto.points
    assert [p.candidate_id for p in points] == [
        c.candidate_id for c in report.candidates
    ]
    fast, slow, busy, tie, lower, excluded, pending = points
    assert fast.values_by_model == tie.values_by_model
    assert fast.candidate_id != tie.candidate_id
    assert fast.status == busy.status == tie.status == "non_dominated"
    assert slow.status == lower.status == "dominated"
    assert slow.dominated_by == lower.dominated_by == fast.candidate_id
    assert slow.strictly_better_metrics == ["p95_request_latency_ms"]
    assert lower.strictly_better_metrics == ["successful_rps", "goodput_rps"]
    assert pending.status == excluded.status == "excluded"
    assert excluded.exclusion_reason == "infeasible"
    assert pending.exclusion_reason == "candidate pending"
    assert f"dominated by {fast.candidate_id}" in render_sweep_report(report)
    before = (tmp_path / "report.json").read_bytes()
    assert write_sweep_report(tmp_path) == report
    assert before == (tmp_path / "report.json").read_bytes()
    assert SweepReport.model_validate_json(before) == report
    assert (
        generate_stored_sweep_report(tmp_path, diagnostics=False).pareto
        == report.pareto
    )


def test_pareto_isolates_environment_workload_and_load(tmp_path: Path) -> None:
    selection = SweepSelection.model_validate(
        {
            "constraints": {"max_failure_rate": 1},
            "objectives": [{"metric": "failure_rate", "direction": "minimize"}],
        }
    )
    report = sweep(
        tmp_path,
        candidate(tmp_path, "base"),
        candidate(tmp_path, "worse", temperature=1, successes=23),
        candidate(tmp_path, "load", concurrency=2, successes=23),
        candidate(tmp_path, "rate", rate=10, successes=23),
        candidate(tmp_path, "version", temperature=0.4, version="other", successes=23),
        candidate(tmp_path, "backend", backend="openai_compatible", successes=23),
        candidate(tmp_path, "budget", budget=16, successes=23),
        selection=selection,
    )
    points = report.pareto.points
    assert [p.comparison_group for p in points] == [1, 1, 2, 3, 4, 5, 6]
    assert points[1].status == "dominated"
    assert all(p.status == "non_dominated" for p in points[2:])
