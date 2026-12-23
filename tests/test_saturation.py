from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from themis.config import BenchmarkDataset, CandidateBenchmarkSpec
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
) -> CandidateRun:
    spec = CandidateBenchmarkSpec.model_validate(
        {
            "name": "offline",
            "models": [model],
            "prompt_template": "{input}",
            "generation": {
                "temperature": temperature,
                "context_length": 512,
                "max_output_tokens": 8,
            },
            "execution": {
                "warmup_runs": 1,
                "repetitions": 24,
                "client_concurrency": concurrency,
                "request_rate_per_second": rate,
            },
            "backend": {
                "type": backend,
                **(
                    {"base_url": "http://localhost:9999"} if backend != "ollama" else {}
                ),
            },
            "dataset": "data.jsonl",
            "scorer": "classification",
            "objectives": {"request": {"require_correct": True}},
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
        root, spec, DATA.root, "offline", run_id=name, started_at=START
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


def sweep(root: Path, *runs: CandidateRun) -> SweepReport:
    manifest = SweepManifest(
        schema_version="1.0",
        sweep_id="offline",
        status="running" if any(r.status == "pending" for r in runs) else "completed",
        dataset=DATA,
        candidates=list(runs),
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
