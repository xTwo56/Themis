from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from themis import workload
from themis.arrivals import plan_arrivals
from themis.config import (
    BenchmarkSpec,
    Objectives,
    SweepSelection,
    SweepSpec,
    load_benchmark,
    load_sweep,
)
from themis.persistence import RunPersistence
from themis.planning import ExperimentPlan, plan_sweep, prepare_sweep
from themis.resources import GpuDeviceSample, ResourceSample
from themis.runner import ModelMeasurement, TrialRecord
from themis.sweep_manifest import CandidateRun, SweepManifest
from themis.sweep_reporting import (
    SweepReport,
    generate_stored_sweep_report,
    render_sweep_report,
)


def write_sweep(
    root: Path,
    parameters: list[dict[str, object]],
    *,
    absolute: bool = False,
    max_candidates: int = 1_000,
    **execution: object,
) -> Path:
    base = root / "bench" / "base.yaml"
    base.parent.mkdir()
    base.write_text(
        yaml.safe_dump(
            {
                "name": "base",
                "models": ["second", "first"],
                "prompt_template": "Answer: {input}",
                "generation": {
                    "temperature": 0.75,
                    "context_length": 8192,
                    "max_output_tokens": 64,
                },
                "execution": {"warmup_runs": 2, "repetitions": 3, **execution},
                "dataset": "data/cases.jsonl",
                "response_mode": "streaming",
                "scorer": "classification",
            }
        ),
        encoding="utf-8",
    )
    path = root / "sweeps" / "sweep.yaml"
    path.parent.mkdir()
    path.write_text(
        yaml.safe_dump(
            {
                "benchmark": str(base) if absolute else "../bench/base.yaml",
                "parameters": parameters,
                "max_candidates": max_candidates,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_sweep_preserves_parameter_and_value_order(tmp_path: Path) -> None:
    parameters = [
        {"name": "temperature", "values": [1.5, 0, 0.3]},
        {"name": "model", "values": ["z:1b", "a:2b"]},
        {"name": "context_length", "values": [4096, 1024]},
        {"name": "request_rate_per_second", "values": [4, 0.5]},
        {"name": "max_output_tokens", "values": [16, 8]},
        {"name": "client_concurrency", "values": [3, 1, 2]},
    ]
    sweep = load_sweep(write_sweep(tmp_path, parameters))

    assert sweep.model_dump()["parameters"] == parameters
    assert (
        SweepSpec.model_validate_json(sweep.model_dump_json()).parameters
        == sweep.parameters
    )


@pytest.mark.parametrize("absolute", [False, True])
def test_sweep_loads_base_and_inherits_unspecified_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, absolute: bool
) -> None:
    path = write_sweep(
        tmp_path,
        [{"name": "context_length", "values": [1024]}],
        absolute=absolute,
        client_concurrency=4,
        request_rate_per_second=2.5,
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    sweep = load_sweep(path)

    base = tmp_path / "bench" / "base.yaml"
    assert sweep.benchmark == str(base)
    assert sweep.base_benchmark == load_benchmark(base)
    assert sweep.base_benchmark.dataset == str(base.parent / "data/cases.jsonl")
    assert sweep.base_benchmark.models == ["second", "first"]
    assert sweep.base_benchmark.execution.client_concurrency == 4
    assert sweep.base_benchmark.execution.request_rate_per_second == 2.5
    assert sweep.base_benchmark.generation.temperature == 0.75
    assert sweep.base_benchmark.response_mode == "streaming"


@pytest.mark.parametrize(
    ("name", "values"),
    [
        ("other", [1]),
        ("client_concurrency_levels", [1, 2]),
        ("model", [" "]),
        ("model", ["a", "a"]),
        ("model", [42]),
        ("model", "a"),
        ("context_length", []),
        ("context_length", [0]),
        ("context_length", [1.0]),
        ("max_output_tokens", [-1]),
        ("max_output_tokens", ["8"]),
        ("workload.target_input_tokens", [0]),
        ("workload.target_input_tokens", [False]),
        ("target_input_tokens", [1, 1]),
        ("target_input_tokens", [1.5]),
        ("temperature", [-0.1]),
        ("temperature", [True]),
        ("temperature", [float("nan")]),
        ("temperature", [1, 1.0]),
        ("client_concurrency", [False]),
        ("client_concurrency", [0]),
        ("client_concurrency", [2, 1, 2]),
        ("request_rate_per_second", [0]),
        ("request_rate_per_second", [float("inf")]),
        ("request_rate_per_second", ["1.5"]),
    ],
)
def test_sweep_rejects_invalid_values(name: str, values: object) -> None:
    with pytest.raises(ValidationError):
        SweepSpec.model_validate(
            {"benchmark": "base.yaml", "parameters": [{"name": name, "values": values}]}
        )


def test_sweep_rejects_empty_duplicate_and_extra_declarations() -> None:
    parameter = {"name": "model", "values": ["only"]}
    document = {"benchmark": "base.yaml", "parameters": [parameter]}
    for invalid in (
        {**document, "benchmark": " "},
        {**document, "parameters": []},
        {**document, "parameters": [parameter, {**parameter, "values": ["other"]}]},
        {**document, "parameters": [{**parameter, "extra": 1}]},
        {**document, "extra": 1},
    ):
        with pytest.raises(ValidationError):
            SweepSpec.model_validate(invalid)


@pytest.mark.parametrize(
    "parameter",
    [
        {"name": "client_concurrency", "values": [1, 2]},
        {"name": "request_rate_per_second", "values": [0.5]},
    ],
)
def test_cold_sweep_validates_every_execution_value(
    tmp_path: Path, parameter: dict
) -> None:
    path = write_sweep(tmp_path, [parameter], mode="cold", warmup_runs=0)
    with pytest.raises(ValidationError, match=rf"(?s){parameter['name']}=.*cold mode"):
        load_sweep(path)


def test_nested_sweep_is_rejected_without_changing_base_behavior(
    tmp_path: Path,
) -> None:
    path = write_sweep(
        tmp_path,
        [{"name": "temperature", "values": [0]}],
        client_concurrency_levels=[2, 1],
    )
    with pytest.raises(ValidationError, match="client_concurrency_levels"):
        load_sweep(path)
    base = load_benchmark(tmp_path / "bench" / "base.yaml")
    assert base.execution.resolved_client_concurrency_levels == [2, 1]


def test_missing_or_invalid_benchmark_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "sweep.yaml"
    path.write_text(
        "benchmark: base.yaml\nparameters: [{name: model, values: [new]}]\n",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        load_sweep(path)
    (tmp_path / "base.yaml").write_text("models: [a, b]", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_sweep(path)


def write_cases(root: Path) -> Path:
    dataset = root / "bench" / "data" / "cases.jsonl"
    dataset.parent.mkdir(parents=True)
    dataset.write_text(
        '{"id":"b","input":"second","expected":"no"}\n'
        '{"id":"a","input":"first","expected":"yes"}\n',
        encoding="utf-8",
    )
    return dataset


def synthetic_sweep(root: Path) -> Path:
    path = write_sweep(
        root,
        [
            {"name": "workload.target_input_tokens", "values": [32, 16]},
            {"name": "max_output_tokens", "values": [4, 8]},
        ],
    )
    base = root / "bench" / "base.yaml"
    document = yaml.safe_load(base.read_text())
    del document["dataset"]
    document["workload"] = {
        "type": "synthetic",
        "target_input_tokens": 16,
        "seed": 42,
        "case_count": 2,
    }
    document["prompt_template"] = "Last word: {input}"
    base.write_text(yaml.safe_dump(document))
    return path


def test_synthetic_sweep_reuses_inputs_and_stable_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sweep = load_sweep(synthetic_sweep(tmp_path))
    generated = []
    generate = workload.generate_synthetic_cases

    def track(settings):
        generated.append(settings.target_input_tokens)
        return generate(settings)

    monkeypatch.setattr(workload, "generate_synthetic_cases", track)
    plan, datasets = prepare_sweep(sweep)
    assert generated == [32, 16]
    assert len(datasets) == 2
    assert plan.total_measured_trials == 48
    assert [list(c.parameters.values()) for c in plan.candidates] == [
        [32, 4],
        [32, 8],
        [16, 4],
        [16, 8],
    ]
    ids = {c.candidate_id for c in plan.candidates}
    assert len(ids) == 4
    for candidate in plan.candidates:
        cases = datasets[candidate.dataset_fingerprint].root
        assert len(cases) == 2
        for case in cases:
            assert (
                len(case.input.split())
                == candidate.benchmark.workload.target_input_tokens
            )
            assert case.expected == case.input.split()[-1]
    assert prepare_sweep(sweep) == (plan, datasets)
    sweep.parameters.reverse()
    assert {c.candidate_id for c in plan_sweep(sweep).candidates} == ids
    sweep.base_benchmark.workload.seed += 1
    assert ids.isdisjoint(c.candidate_id for c in plan_sweep(sweep).candidates)


def test_length_sweep_requires_synthetic_and_unique_axes(tmp_path: Path) -> None:
    path = write_sweep(tmp_path, [{"name": "target_input_tokens", "values": [8]}])
    with pytest.raises(ValidationError, match="requires a synthetic workload"):
        load_sweep(path)
    with pytest.raises(ValidationError, match="unique"):
        SweepSpec.model_validate(
            {
                "benchmark": "base.yaml",
                "parameters": [
                    {"name": "target_input_tokens", "values": [4]},
                    {"name": "workload.target_input_tokens", "values": [8]},
                ],
            }
        )


def test_context_budget_checks_formatted_prompts_and_reused_inputs(
    tmp_path: Path,
) -> None:
    sweep = load_sweep(synthetic_sweep(tmp_path))
    # 32 input units, 11 prompt bytes, 4 uncertainty units and up to 8 output tokens.
    sweep.base_benchmark.generation.context_length = 55
    assert plan_sweep(sweep).candidate_count == 4
    sweep.base_benchmark.generation.context_length = 54
    with pytest.raises(
        ValueError, match=r"invalid candidate.*32.*8.*overhead 11.*reserve 4"
    ):
        plan_sweep(sweep)
    sweep.base_benchmark.prompt_template = "{input:.2}"
    with pytest.raises(ValueError, match="preserve the full synthetic input"):
        plan_sweep(sweep)


@pytest.fixture
def measured_sweep(tmp_path: Path) -> SweepManifest:
    path = write_sweep(
        tmp_path,
        [{"name": "temperature", "values": [1, 0]}],
        repetitions=1,
        client_concurrency=2,
        request_rate_per_second=3.0,
    )
    write_cases(tmp_path)
    sweep = load_sweep(path)
    sweep.base_benchmark.objectives = Objectives.model_validate(
        {"request": {"require_correct": True, "max_ttft_ms": 0.000012}}
    )
    sweep.base_benchmark.resources.enabled = True
    sweep.base_benchmark.resources.gpu_provider = "auto"
    plan, dataset = prepare_sweep(sweep)
    candidates = []
    start = datetime.now(UTC)
    for index, item in enumerate(plan.candidates):
        candidate = CandidateRun(
            **item.model_dump(), run_id=f"child-{index}", status="completed"
        )
        candidates.append(candidate)
        store = RunPersistence.create(
            tmp_path, item.benchmark, dataset.root, "offline", run_id=candidate.run_id
        )
        for model_index, model in enumerate(item.benchmark.models):
            scale = (index + 1) * (model_index + 1)
            for i, case in enumerate(dataset.root):
                measurement = ModelMeasurement(
                    model_name=model,
                    case_id=case.id,
                    repetition=1,
                    sequence_index=model_index * 2 + i + 1,
                    client_concurrency=2,
                    request_rate_per_second=3.0,
                    scheduled_offset_ns=i * 333333333,
                    scheduling_delay_ns=0,
                    response_text="yes",
                    raw_response={},
                    is_correct=i >= index,
                    score=float(i >= index),
                    client_duration_ns=scale * (10, 90)[i],
                    ttft_ns=scale * (2, 6)[i],
                    output_token_count=scale * (2, 6)[i],
                    output_duration_ns=(1, 3)[i] * 1_000_000_000,
                )
                store.append_trial(
                    TrialRecord(
                        schema_version="1.0",
                        status="succeeded",
                        execution_mode="warm",
                        started_at=start + timedelta(seconds=i),
                        finished_at=start + timedelta(seconds=i + 1),
                        measurement=measurement,
                        **measurement.model_dump(include=set(TrialRecord.model_fields)),
                    )
                )
        if index == 0:
            store.append_resource(
                ResourceSample(
                    schema_version="1.0",
                    timestamp=start,
                    model_name="second",
                    client_concurrency=2,
                    request_rate_per_second=3.0,
                    system_cpu_percent=55,
                    system_ram_used_bytes=123,
                    process_rss_bytes=45,
                    gpu_devices=[
                        GpuDeviceSample(
                            device_id="0",
                            name="test",
                            utilization_percent=25,
                            vram_used_bytes=100,
                            vram_total_bytes=256,
                        )
                    ],
                )
            )
            store.append_resource(
                ResourceSample(
                    schema_version="1.0",
                    timestamp=start + timedelta(seconds=1),
                    model_name="second",
                    client_concurrency=2,
                    request_rate_per_second=3.0,
                    system_cpu_percent=75,
                    system_ram_used_bytes=100,
                    process_rss_bytes=45,
                )
            )
        store.mark_completed()
    manifest = SweepManifest(
        schema_version="1.0",
        sweep_id="example",
        status="completed",
        dataset=dataset,
        candidates=candidates,
    )
    return manifest


def test_report_keeps_each_candidate_and_phase_statistically_independent(
    tmp_path: Path,
    measured_sweep: SweepManifest,
) -> None:
    (tmp_path / "sweep.json").write_text(measured_sweep.model_dump_json())
    report = generate_stored_sweep_report(tmp_path)
    assert "feasibility" not in report.model_dump_json()
    groups = [g for candidate in report.candidates for g in candidate.groups]
    assert [g.goodput.requests_per_second for g in groups] == [1, 1, 0.5, 0]
    assert render_sweep_report(report).count("goodput:") == 4
    assert [g.model_name for g in groups] == ["second", "first"] * 2
    assert all(
        g.client_concurrency == 2 and g.offered_requests_per_second == 3 for g in groups
    )
    assert [g.client_duration_ns.median for g in groups] == [50, 100, 100, 200]
    assert [g.client_duration_ns.p95 for g in groups] == [90, 180, 180, 360]
    assert [g.ttft_ns.median for g in groups] == [4, 8, 8, 16]
    assert [g.ttft_ns.p95 for g in groups] == [6, 12, 12, 24]
    assert [g.scoring.mean_score for g in groups] == [1, 1, 0.5, 0.5]
    assert [g.output_tokens_per_second for g in groups] == [2, 4, 4, 8]
    assert all(g.prompt_tokens_per_second is None for g in groups)
    assert all(g.prompt_token_count is None for g in groups)
    assert all(
        g.observation_counts["prompt_token_count"].missing_count == 2 for g in groups
    )
    assert groups[0].resource_summary.system_cpu_percent.mean == 65
    cpu = groups[0].resource_correlations[0].metrics[0]
    assert cpu.client_duration_ns.coefficient == pytest.approx(1)
    assert all(g.resource_correlations[0].sampled_trial_count == 0 for g in groups[1:])
    assert "Pearson r (benchmark_host, initial)" in render_sweep_report(report)
    assert SweepReport.model_validate_json(report.model_dump_json()) == report
    assert groups[0].resource_summary.gpu_devices[0].vram_used_bytes.peak == 100
    assert all(g.resource_summary is None for g in groups[1:])


def test_poisson_rate_sweep_inherits_seed_and_scales_intervals(tmp_path: Path) -> None:
    path = write_sweep(
        tmp_path,
        [{"name": "request_rate_per_second", "values": [2, 4]}],
        request_rate_per_second=1,
        arrival_distribution="poisson",
        arrival_seed=123,
    )
    write_cases(tmp_path)
    plan = plan_sweep(load_sweep(path))
    slow, fast = [c.benchmark.execution for c in plan.candidates]
    assert slow.arrival_distribution == fast.arrival_distribution == "poisson"
    assert slow.arrival_seed == fast.arrival_seed == 123
    assert plan_arrivals(slow, 6) == pytest.approx(
        [2 * x for x in plan_arrivals(fast, 6)], abs=1
    )
    assert ExperimentPlan.model_validate_json(plan.model_dump_json()) == plan


def test_plan_order_model_selection_and_trial_counts(tmp_path: Path) -> None:
    parameters = [
        {"name": "temperature", "values": [0.5, 0]},
        {"name": "model", "values": ["z", "a"]},
        {"name": "client_concurrency", "values": [3, 1]},
        {"name": "request_rate_per_second", "values": [2.5]},
        {"name": "context_length", "values": [4096]},
        {"name": "max_output_tokens", "values": [12]},
    ]
    sweep = load_sweep(write_sweep(tmp_path, parameters, max_candidates=8))
    write_cases(tmp_path)
    plan = plan_sweep(sweep)

    assert plan.candidate_count == 8
    assert plan.total_measured_trials == 48
    assert [list(c.parameters.values())[:3] for c in plan.candidates] == [
        [0.5, "z", 3],
        [0.5, "z", 1],
        [0.5, "a", 3],
        [0.5, "a", 1],
        [0, "z", 3],
        [0, "z", 1],
        [0, "a", 3],
        [0, "a", 1],
    ]
    for candidate in plan.candidates:
        assert list(candidate.parameters) == [p["name"] for p in parameters]
        assert candidate.measured_trial_count == 6
        spec = candidate.benchmark
        assert isinstance(spec, BenchmarkSpec)
        assert spec.models == [candidate.parameters["model"]]
        assert spec.generation.temperature == candidate.parameters["temperature"]
        assert spec.generation.context_length == 4096
        assert spec.generation.max_output_tokens == 12
        assert (
            spec.execution.client_concurrency
            == candidate.parameters["client_concurrency"]
        )
        assert spec.execution.request_rate_per_second == 2.5
    assert ExperimentPlan.model_validate_json(plan.model_dump_json()) == plan
    with pytest.raises(ValidationError, match="at least 2"):
        BenchmarkSpec.model_validate(plan.candidates[0].benchmark.model_dump())


def test_plan_inherits_all_models_and_isolates_nested_settings(tmp_path: Path) -> None:
    sweep = load_sweep(
        write_sweep(
            tmp_path,
            [{"name": "temperature", "values": [0.75, 1]}],
            client_concurrency=5,
            request_rate_per_second=3,
        )
    )
    write_cases(tmp_path)
    plan = plan_sweep(sweep)
    first, second = (c.benchmark for c in plan.candidates)
    assert plan.total_measured_trials == 24
    assert first.model_dump() == sweep.base_benchmark.model_dump()
    first.models.reverse()
    first.generation.context_length = 1
    first.execution.repetitions = 10
    first.resources.enabled = True
    for other in (second, sweep.base_benchmark):
        assert other.models == ["second", "first"]
        assert other.generation.context_length == 8192
        assert other.execution.repetitions == 3
        assert not other.resources.enabled


def test_candidate_ids_follow_effective_configuration_and_dataset(
    tmp_path: Path,
) -> None:
    parameters = [
        {"name": "context_length", "values": [2048, 1024]},
        {"name": "temperature", "values": [0.25, 0.5]},
    ]
    sweep = load_sweep(write_sweep(tmp_path, parameters))
    dataset = write_cases(tmp_path)
    plan = plan_sweep(sweep)
    assert plan == plan_sweep(sweep)
    ids = {candidate.candidate_id: candidate.benchmark for candidate in plan.candidates}
    assert len(ids) == 4
    sweep.parameters.reverse()
    sweep.parameters[0].values.reverse()
    assert {c.candidate_id: c.benchmark for c in plan_sweep(sweep).candidates} == ids
    dataset.write_text(
        '{"id":"new","input":"new","expected":"yes"}\n', encoding="utf-8"
    )
    assert ids.keys().isdisjoint(c.candidate_id for c in plan_sweep(sweep).candidates)


def test_planner_counts_only_validated_dataset_records(tmp_path: Path) -> None:
    sweep = load_sweep(write_sweep(tmp_path, [{"name": "model", "values": ["m"]}]))
    dataset = write_cases(tmp_path)
    dataset.write_text(
        '{"id":"bad","input":"question","expected":1}\n', encoding="utf-8"
    )
    with pytest.raises(
        ValueError, match="classification requires a string expectation"
    ):
        plan_sweep(sweep)


@pytest.mark.parametrize("limit", [0, -1, True, "4", 1.5])
def test_candidate_limit_is_strict_and_positive(limit: object) -> None:
    with pytest.raises(ValidationError, match="max_candidates"):
        SweepSpec.model_validate(
            {
                "benchmark": "base.yaml",
                "parameters": [{"name": "temperature", "values": [0]}],
                "max_candidates": limit,
            }
        )


def test_candidate_limit_precedes_dataset_loading_and_expansion(tmp_path: Path) -> None:
    sweep = load_sweep(
        write_sweep(
            tmp_path,
            [
                {"name": "context_length", "values": [4096, 8192]},
                {"name": "temperature", "values": [1, 0, 0.5]},
            ],
            max_candidates=5,
        )
    )
    with pytest.raises(ValueError, match="6 candidates.*max_candidates=5"):
        plan_sweep(sweep)


def test_planner_revalidates_generated_config_with_candidate_context(
    tmp_path: Path,
) -> None:
    sweep = load_sweep(
        write_sweep(
            tmp_path,
            [
                {"name": "client_concurrency", "values": [1]},
            ],
            mode="cold",
            warmup_runs=0,
        )
    )
    write_cases(tmp_path)
    # Simulate an invalid combination introduced after loading.
    sweep.parameters[0].values.append(2)
    with pytest.raises(
        ValueError, match=r"(?s)invalid candidate.*client_concurrency.*2.*cold mode"
    ):
        plan_sweep(sweep)


def test_selection_checks_all_models_and_limits_independently(
    tmp_path: Path,
    measured_sweep: SweepManifest,
) -> None:
    constraints = {
        "max_p95_request_latency_ms": 0.00018,
        "max_p95_scheduled_to_completion_ms": 0.00018,
        "max_p95_ttft_ms": 0.000012,
        "min_successful_rps": 1,
        "min_goodput_rps": 0.5,
        "min_pass_rate": 0.5,
        "max_failure_rate": 0,
    }
    measured_sweep.selection = SweepSelection.model_validate(
        {"constraints": constraints}
    )
    (tmp_path / "sweep.json").write_text(measured_sweep.model_dump_json())
    report = generate_stored_sweep_report(tmp_path, diagnostics=False)
    feasible, infeasible = [candidate.feasibility for candidate in report.candidates]
    assert feasible.status == "feasible"
    assert infeasible.status == "infeasible"
    assert infeasible.by_model["second"].status == "feasible"
    checks = infeasible.by_model["first"].checks
    assert set(checks) == set(constraints)
    assert checks["min_pass_rate"].status == "passed"
    assert checks["min_goodput_rps"].observed == 0
    assert checks["min_goodput_rps"].status == "failed"
    assert checks["max_p95_ttft_ms"].observed == 0.000024
    assert checks["max_p95_request_latency_ms"].status == "failed"
    assert checks["max_p95_scheduled_to_completion_ms"].status == "failed"
    assert checks["min_successful_rps"].observed == 1
    assert "Feasibility: infeasible" in render_sweep_report(report)
    assert SweepReport.model_validate_json(report.model_dump_json()) == report


def test_resource_limits_preserve_host_scope_and_missing_observations(
    tmp_path: Path,
    measured_sweep: SweepManifest,
) -> None:
    measured_sweep.selection = SweepSelection.model_validate(
        {
            "constraints": {
                "max_peak_host_ram_mib": 123 / 2**20,
                "max_peak_device_vram_mib": 1,
                "min_pass_rate": 1,
            }
        }
    )
    store = RunPersistence.open(tmp_path / "child-0")
    store.append_resource(
        ResourceSample(
            schema_version="1.0",
            timestamp=datetime.now(UTC),
            model_name="second",
            client_concurrency=2,
            request_rate_per_second=3.0,
            system_cpu_percent=25,
            system_ram_used_bytes=90,
            process_rss_bytes=20,
            gpu_devices=[
                GpuDeviceSample(
                    device_id=str(i),
                    name="test",
                    utilization_percent=0,
                    vram_used_bytes=used,
                    vram_total_bytes=2**22,
                )
                for i, used in enumerate([2**19, 2**20])
            ],
        )
    )
    (tmp_path / "sweep.json").write_text(measured_sweep.model_dump_json())
    report = generate_stored_sweep_report(tmp_path)
    first, second = [c.feasibility for c in report.candidates]
    assert first.status == "indeterminate"
    assert first.by_model["second"].status == "feasible"
    checks = first.by_model["second"].checks
    assert checks["max_peak_host_ram_mib"].observed == 123 / 2**20
    gpu = checks["max_peak_device_vram_mib"]
    assert (gpu.observed, gpu.unit, gpu.scope, gpu.device_id) == (
        1,
        "MiB",
        "benchmark_host",
        "1",
    )
    for name in ("max_peak_host_ram_mib", "max_peak_device_vram_mib"):
        missing = first.by_model["first"].checks[name]
        assert missing.observed is None and missing.status == "unavailable"
    # A known quality violation remains decisive when host readings are absent.
    assert second.status == "infeasible"
    assert "benchmark_host, GPU 1" in render_sweep_report(report)


def test_partial_and_pending_candidates_cannot_pass(
    tmp_path: Path,
    measured_sweep: SweepManifest,
) -> None:
    measured_sweep.selection = SweepSelection.model_validate(
        {"constraints": {"min_pass_rate": 1}}
    )
    measured_sweep.status = "running"
    measured_sweep.candidates[0].status = "running"
    measured_sweep.candidates[1].status = "pending"
    measured_sweep.candidates[1].run_id = "pending"
    (tmp_path / "sweep.json").write_text(measured_sweep.model_dump_json())
    report = generate_stored_sweep_report(tmp_path)
    for candidate in report.candidates:
        result = candidate.feasibility
        assert result.status == "indeterminate"
        assert candidate.status in result.incomplete_reason
        assert result.by_model["first"].checks["min_pass_rate"].observed is None


@pytest.mark.parametrize(
    "constraints",
    [
        {},
        {"min_goodput_rps": 2},
        {"max_p95_scheduled_to_completion_ms": 500},
        {"max_peak_host_ram_mib": 1024},
        {"max_peak_device_vram_mib": 512},
        {"min_pass_rate": 1.1},
        {"max_failure_rate": -1},
        {"min_successful_rps": True},
        {"max_p95_request_latency_ms": "2s"},
        {"max_p95_ttft_ms": float("inf")},
        {"max_peak_host_ram_mb": 128},
        {"min_successful_rps": 0},
    ],
)
def test_invalid_or_incompatible_selection(tmp_path: Path, constraints: dict) -> None:
    path = write_sweep(tmp_path, [{"name": "temperature", "values": [0]}])
    document = yaml.safe_load(path.read_text())
    document["selection"] = {"constraints": constraints}
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValidationError):
        load_sweep(path)


def test_selection_checks_swept_rate_and_streaming_compatibility(
    tmp_path: Path,
) -> None:
    path = write_sweep(
        tmp_path, [{"name": "request_rate_per_second", "values": [2, 4]}]
    )
    document = yaml.safe_load(path.read_text())
    document["selection"] = {
        "constraints": {
            "max_p95_scheduled_to_completion_ms": 500,
            "max_p95_ttft_ms": 120,
        }
    }
    path.write_text(yaml.safe_dump(document))
    assert load_sweep(path).selection.constraints.max_p95_ttft_ms == 120
    base = tmp_path / "bench" / "base.yaml"
    benchmark = yaml.safe_load(base.read_text())
    benchmark["response_mode"] = "buffered"
    base.write_text(yaml.safe_dump(benchmark))
    with pytest.raises(ValidationError, match="require streaming"):
        load_sweep(path)


def test_selection_missing_stream_timing_is_unavailable(
    tmp_path: Path,
    measured_sweep: SweepManifest,
) -> None:
    measured_sweep.selection = SweepSelection.model_validate(
        {
            "constraints": {
                "max_p95_estimated_tpot_ms": 500,
            }
        }
    )
    (tmp_path / "sweep.json").write_text(measured_sweep.model_dump_json())
    report = generate_stored_sweep_report(tmp_path)
    for candidate in report.candidates:
        assert candidate.feasibility.status == "indeterminate"
        for phase in candidate.feasibility.by_model.values():
            check = phase.checks["max_p95_estimated_tpot_ms"]
            assert check.observed is None and check.status == "unavailable"


def test_pareto_keeps_model_phases_and_handles_missing_memory(
    tmp_path: Path,
    measured_sweep: SweepManifest,
) -> None:
    objectives = [
        {"metric": "p95_ttft_ms", "direction": "minimize"},
        {"metric": "pass_rate", "direction": "maximize"},
    ]

    def analyze(constraints):
        measured_sweep.selection = SweepSelection.model_validate(
            {
                "constraints": constraints,
                "objectives": objectives,
            }
        )
        (tmp_path / "sweep.json").write_text(measured_sweep.model_dump_json())
        return generate_stored_sweep_report(tmp_path).pareto.points

    first, second = analyze({"max_failure_rate": 0})
    assert first.values_by_model["second"]["p95_ttft_ms"] == 0.000006
    assert first.values_by_model["first"]["p95_ttft_ms"] == 0.000012
    # The first candidate alone has a GPU recorded, so compare within each environment.
    assert first.comparison_group != second.comparison_group
    assert first.status == second.status == "non_dominated"
    first, second = analyze({"max_peak_host_ram_mib": 1})
    assert first.exclusion_reason == second.exclusion_reason == "indeterminate"
    objectives.extend(
        [
            {"metric": "peak_device_vram_mib", "direction": "minimize"},
            {"metric": "peak_host_ram_mib", "direction": "minimize"},
        ]
    )
    first, second = analyze({"max_failure_rate": 0})
    assert first.status == second.status == "excluded"
    assert first.values_by_model["second"]["peak_device_vram_mib"] == 100 / 2**20
    assert first.values_by_model["second"]["peak_host_ram_mib"] == 123 / 2**20
    assert first.values_by_model["first"]["peak_device_vram_mib"] is None
    assert "first/peak_device_vram_mib" in first.exclusion_reason


@pytest.mark.parametrize(
    "objectives",
    [
        [],
        [{"metric": "pass_rate"}],
        [{"metric": "pass_rate", "direction": "auto"}],
        [{"metric": "unknown", "direction": "minimize"}],
        [{"metric": "goodput_rps", "direction": "maximize"}],
        [{"metric": "peak_host_ram_mib", "direction": "minimize"}],
        [
            {"metric": "pass_rate", "direction": "minimize"},
            {"metric": "pass_rate", "direction": "maximize"},
        ],
    ],
)
def test_pareto_rejects_invalid_objectives(tmp_path: Path, objectives: list) -> None:
    path = write_sweep(tmp_path, [{"name": "temperature", "values": [0]}])
    document = yaml.safe_load(path.read_text())
    document["selection"] = {
        "constraints": {"max_failure_rate": 1},
        "objectives": objectives,
    }
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValidationError):
        load_sweep(path)


def test_pareto_respects_explicit_directions_across_all_phases(
    tmp_path: Path,
    measured_sweep: SweepManifest,
) -> None:
    # These two candidates have identical platform metadata. Remove the optional
    # GPU inventory from the fixture to compare them in the same environment.
    (tmp_path / "child-0" / "resources.jsonl").write_text("")

    def points(direction: str):
        measured_sweep.selection = SweepSelection.model_validate(
            {
                "constraints": {"max_failure_rate": 0},
                "objectives": [
                    {"metric": "pass_rate", "direction": "maximize"},
                    {"metric": "p95_request_latency_ms", "direction": direction},
                ],
            }
        )
        (tmp_path / "sweep.json").write_text(measured_sweep.model_dump_json())
        return generate_stored_sweep_report(tmp_path).pareto.points

    first, second = points("minimize")
    assert second.dominated_by == first.candidate_id
    assert second.strictly_better_metrics == [
        "second/pass_rate",
        "second/p95_request_latency_ms",
        "first/pass_rate",
        "first/p95_request_latency_ms",
    ]
    first, second = points("maximize")
    assert first.status == second.status == "non_dominated"
