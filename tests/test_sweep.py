from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from themis.config import SweepSpec, load_benchmark, load_sweep


def write_sweep(
    root: Path,
    parameters: list[dict[str, object]],
    *,
    absolute: bool = False,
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
    with pytest.raises(ValidationError, match="cold mode"):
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
