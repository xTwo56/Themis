from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from themis.config import (
    BenchmarkSpec,
    ExecutionConfig,
    NumericToleranceScorerConfig,
    RegexScorerConfig,
    ResourceConfig,
    load_benchmark,
    load_dataset,
)
from themis.ollama import OllamaBackend


def valid_benchmark_document() -> dict[str, object]:
    return {
        "name": "test-benchmark",
        "models": ["model-a", "model-b"],
        "prompt_template": "Classify: {input}",
        "generation": {
            "temperature": 0.0,
            "max_output_tokens": 8,
            "context_length": 4096,
        },
        "execution": {
            "warmup_runs": 0,
            "repetitions": 3,
            "mode": "cold",
        },
        "dataset": "datasets/test.jsonl",
        "scorer": "classification",
        "ollama_base_url": "http://localhost:11434",
        "request_timeout_seconds": 12.5,
    }


def test_regex_scorer_configuration_defaults_and_validation() -> None:
    document = valid_benchmark_document()
    document["scorer"] = {"type": "regex"}

    benchmark = BenchmarkSpec.model_validate(document)

    assert benchmark.scorer == RegexScorerConfig(
        type="regex",
        mode="fullmatch",
        ignore_case=False,
        timeout_seconds=0.1,
        trim_response=True,
    )

    for invalid in (
        {"type": "regex", "mode": "prefix"},
        {"type": "regex", "timeout_seconds": 0},
        {"type": "regex", "timeout_seconds": -1},
        {"type": "regex", "timeout_seconds": float("inf")},
    ):
        document["scorer"] = invalid
        with pytest.raises(ValidationError):
            BenchmarkSpec.model_validate(document)


def test_execution_config_rejects_zero_repetitions() -> None:
    with pytest.raises(ValidationError):
        ExecutionConfig(
            warmup_runs=0,
            repetitions=0,
        )


def test_load_benchmark_returns_valid_spec(tmp_path: Path) -> None:
    benchmark_path = tmp_path / "benchmark.yaml"

    benchmark_path.write_text(
        """
name: test-benchmark

models:
  - model-a
  - model-b

prompt_template: |
  Classify this text: {input}

generation:
  temperature: 0.0
  max_output_tokens: 8
  context_length: 4096

execution:
  warmup_runs: 1
  repetitions: 3

dataset: datasets/test.jsonl
scorer: classification
""".strip(),
        encoding="utf-8",
    )

    benchmark = load_benchmark(benchmark_path)

    assert benchmark.name == "test-benchmark"
    assert benchmark.models == ["model-a", "model-b"]
    assert benchmark.execution.warmup_runs == 1
    assert benchmark.execution.repetitions == 3
    assert benchmark.execution.mode == "warm"
    assert str(benchmark.ollama_base_url) == "http://127.0.0.1:11434/"
    assert benchmark.request_timeout_seconds == 60.0
    assert benchmark.response_mode == "buffered"


def test_benchmark_spec_accepts_execution_configuration() -> None:
    benchmark = BenchmarkSpec.model_validate(valid_benchmark_document())

    assert benchmark.execution.mode == "cold"
    assert str(benchmark.ollama_base_url) == "http://localhost:11434/"
    assert benchmark.request_timeout_seconds == 12.5


def test_execution_config_accepts_fixed_request_rate() -> None:
    execution = ExecutionConfig(
        warmup_runs=1,
        repetitions=1,
        mode="warm",
        client_concurrency=3,
        request_rate_per_second=12.5,
    )

    assert execution.client_concurrency == 3
    assert execution.request_rate_per_second == 12.5


@pytest.mark.parametrize("request_rate", [0, -1])
def test_execution_config_rejects_nonpositive_request_rate(
    request_rate: float,
) -> None:
    with pytest.raises(ValidationError):
        ExecutionConfig(
            warmup_runs=1,
            repetitions=1,
            mode="warm",
            request_rate_per_second=request_rate,
        )


def test_execution_config_rejects_fixed_rate_for_cold_mode() -> None:
    with pytest.raises(ValidationError, match="cold mode does not allow fixed"):
        ExecutionConfig(
            warmup_runs=0,
            repetitions=1,
            mode="cold",
            request_rate_per_second=1,
        )


def test_execution_config_rejects_fixed_rate_with_concurrency_sweep() -> None:
    with pytest.raises(ValidationError, match="concurrency sweeps"):
        ExecutionConfig(
            warmup_runs=1,
            repetitions=1,
            mode="warm",
            client_concurrency_levels=[1, 2],
            request_rate_per_second=1,
        )


def test_resource_config_defaults_to_disabled() -> None:
    benchmark = BenchmarkSpec.model_validate(valid_benchmark_document())

    assert benchmark.resources == ResourceConfig(
        enabled=False,
        sample_interval_seconds=0.5,
    )


def test_backend_defaults_to_ollama_for_existing_configuration() -> None:
    benchmark = BenchmarkSpec.model_validate(valid_benchmark_document())

    assert benchmark.backend.type == "ollama"


def test_openai_compatible_backend_configuration_is_validated() -> None:
    document = valid_benchmark_document()
    document["execution"] = {"warmup_runs": 1, "repetitions": 1, "mode": "warm"}
    document["backend"] = {
        "type": "openai_compatible",
        "base_url": "http://localhost:8080/",
        "api_key_env": "THEMIS_TEST_API_KEY",
    }

    benchmark = BenchmarkSpec.model_validate(document)

    assert benchmark.backend.type == "openai_compatible"
    assert str(benchmark.backend.base_url) == "http://localhost:8080/"
    assert benchmark.backend.api_key_env == "THEMIS_TEST_API_KEY"


def test_openai_compatible_backend_rejects_cold_mode() -> None:
    document = valid_benchmark_document()
    document["backend"] = {
        "type": "openai_compatible",
        "base_url": "http://localhost:8080",
    }

    with pytest.raises(ValidationError, match="does not support cold mode"):
        BenchmarkSpec.model_validate(document)


@pytest.mark.parametrize(
    "backend",
    [
        {"type": "openai_compatible", "base_url": "not-a-url"},
        {
            "type": "openai_compatible",
            "base_url": "http://localhost:8080",
            "api_key_env": "INVALID-NAME",
        },
        {"type": "unknown", "base_url": "http://localhost:8080"},
    ],
)
def test_backend_configuration_rejects_invalid_values(
    backend: dict[str, object],
) -> None:
    document = valid_benchmark_document()
    document["execution"] = {"warmup_runs": 1, "repetitions": 1, "mode": "warm"}
    document["backend"] = backend

    with pytest.raises(ValidationError):
        BenchmarkSpec.model_validate(document)


@pytest.mark.parametrize("sample_interval", [0, -0.1])
def test_resource_config_rejects_nonpositive_interval(
    sample_interval: float,
) -> None:
    with pytest.raises(ValidationError):
        ResourceConfig(enabled=True, sample_interval_seconds=sample_interval)


@pytest.mark.parametrize("response_mode", ["buffered", "streaming"])
def test_benchmark_spec_accepts_response_modes(response_mode: str) -> None:
    document = valid_benchmark_document()
    document["response_mode"] = response_mode

    benchmark = BenchmarkSpec.model_validate(document)

    assert benchmark.response_mode == response_mode


def test_benchmark_spec_rejects_unsupported_response_mode() -> None:
    document = valid_benchmark_document()
    document["response_mode"] = "events"

    with pytest.raises(ValidationError):
        BenchmarkSpec.model_validate(document)


@pytest.mark.parametrize(
    ("base_url", "generate_url", "version_url"),
    [
        (
            "http://localhost:11434",
            "http://localhost:11434/api/generate",
            "http://localhost:11434/api/version",
        ),
        (
            "http://localhost:11434/",
            "http://localhost:11434/api/generate",
            "http://localhost:11434/api/version",
        ),
    ],
)
def test_benchmark_spec_joins_ollama_urls(
    base_url: str,
    generate_url: str,
    version_url: str,
) -> None:
    document = valid_benchmark_document()
    document["ollama_base_url"] = base_url

    benchmark = BenchmarkSpec.model_validate(document)

    backend = OllamaBackend(benchmark, object())  # type: ignore[arg-type]
    assert backend.generate_url == generate_url
    assert backend.version_url == version_url


def test_benchmark_spec_rejects_invalid_ollama_url() -> None:
    document = valid_benchmark_document()
    document["ollama_base_url"] = "not a URL"

    with pytest.raises(ValidationError):
        BenchmarkSpec.model_validate(document)


@pytest.mark.parametrize("timeout", [0.0, -1.0])
def test_benchmark_spec_rejects_non_positive_timeout(timeout: float) -> None:
    document = valid_benchmark_document()
    document["request_timeout_seconds"] = timeout

    with pytest.raises(ValidationError):
        BenchmarkSpec.model_validate(document)


def test_execution_config_rejects_unsupported_mode() -> None:
    with pytest.raises(ValidationError):
        ExecutionConfig(warmup_runs=0, repetitions=1, mode="mixed")


def test_execution_config_defaults_to_one_client_request() -> None:
    execution = ExecutionConfig(warmup_runs=1, repetitions=1)

    assert execution.client_concurrency == 1


@pytest.mark.parametrize("client_concurrency", [0, -1])
def test_execution_config_rejects_non_positive_client_concurrency(
    client_concurrency: int,
) -> None:
    with pytest.raises(ValidationError):
        ExecutionConfig(
            warmup_runs=1,
            repetitions=1,
            client_concurrency=client_concurrency,
        )


def test_execution_config_rejects_concurrent_cold_execution() -> None:
    with pytest.raises(ValidationError, match="cold mode requires"):
        ExecutionConfig(
            warmup_runs=0,
            repetitions=1,
            mode="cold",
            client_concurrency=2,
        )


def test_execution_config_accepts_concurrent_warm_execution() -> None:
    execution = ExecutionConfig(
        warmup_runs=1,
        repetitions=1,
        mode="warm",
        client_concurrency=3,
    )

    assert execution.client_concurrency == 3


def test_execution_config_resolves_single_concurrency_as_one_level() -> None:
    execution = ExecutionConfig(
        warmup_runs=1,
        repetitions=1,
        mode="warm",
        client_concurrency=3,
    )

    assert execution.client_concurrency_levels is None
    assert execution.resolved_client_concurrency_levels == [3]


def test_execution_config_preserves_declared_sweep_order() -> None:
    execution = ExecutionConfig(
        warmup_runs=1,
        repetitions=1,
        mode="warm",
        client_concurrency_levels=[3, 1, 2],
    )

    assert execution.resolved_client_concurrency_levels == [3, 1, 2]
    assert execution.model_dump() == {
        "warmup_runs": 1,
        "repetitions": 1,
        "mode": "warm",
        "client_concurrency_levels": [3, 1, 2],
    }


@pytest.mark.parametrize("levels", [[], [1, 1], [0, 1], [-1]])
def test_execution_config_rejects_invalid_concurrency_levels(
    levels: list[int],
) -> None:
    with pytest.raises(ValidationError):
        ExecutionConfig(
            warmup_runs=1,
            repetitions=1,
            client_concurrency_levels=levels,
        )


def test_execution_config_rejects_both_concurrency_fields() -> None:
    with pytest.raises(ValidationError, match="either client_concurrency"):
        ExecutionConfig.model_validate(
            {
                "warmup_runs": 1,
                "repetitions": 1,
                "client_concurrency": 1,
                "client_concurrency_levels": [1, 2],
            }
        )


def test_execution_config_rejects_concurrent_cold_sweep() -> None:
    with pytest.raises(ValidationError, match="cold mode requires"):
        ExecutionConfig(
            warmup_runs=0,
            repetitions=1,
            mode="cold",
            client_concurrency_levels=[1, 2],
        )


def test_execution_config_rejects_cold_mode_with_warmups() -> None:
    with pytest.raises(ValidationError):
        ExecutionConfig(warmup_runs=1, repetitions=1, mode="cold")


def test_execution_config_rejects_warm_mode_without_warmups() -> None:
    with pytest.raises(ValidationError):
        ExecutionConfig(warmup_runs=0, repetitions=1, mode="warm")


@pytest.mark.parametrize("models", [["model-a", ""], ["model-a", "   "]])
def test_benchmark_spec_rejects_empty_model_names(models: list[str]) -> None:
    document = valid_benchmark_document()
    document["models"] = models

    with pytest.raises(ValidationError):
        BenchmarkSpec.model_validate(document)


def test_benchmark_spec_rejects_duplicate_models() -> None:
    document = valid_benchmark_document()
    document["models"] = ["model-b", "model-a", "model-b"]

    with pytest.raises(ValidationError):
        BenchmarkSpec.model_validate(document)


def test_benchmark_spec_preserves_model_order() -> None:
    document = valid_benchmark_document()
    document["models"] = ["model-c", "model-a", "model-b"]

    benchmark = BenchmarkSpec.model_validate(document)

    assert benchmark.models == ["model-c", "model-a", "model-b"]


@pytest.mark.parametrize(
    "template",
    [
        "Classify: {input}",
        "Classify: {input!r}",
        "Classify: {input:>20}",
        "Literal {{brace}}: {input}",
    ],
)
def test_benchmark_spec_accepts_valid_input_templates(template: str) -> None:
    document = valid_benchmark_document()
    document["prompt_template"] = template

    benchmark = BenchmarkSpec.model_validate(document)

    assert benchmark.prompt_template == template


@pytest.mark.parametrize(
    "template",
    [
        "No replacement field",
        "Malformed {input",
        "Unsupported {text}",
        "Too many {input} and {input}",
        "Nested format {input:{width}}",
    ],
)
def test_benchmark_spec_rejects_invalid_templates(template: str) -> None:
    document = valid_benchmark_document()
    document["prompt_template"] = template

    with pytest.raises(ValidationError):
        BenchmarkSpec.model_validate(document)


def test_load_benchmark_resolves_relative_dataset_from_yaml_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    benchmark_directory = tmp_path / "benchmark"
    dataset_path = benchmark_directory / "data" / "cases.jsonl"
    dataset_path.parent.mkdir(parents=True)
    dataset_path.write_text(
        '{"id":"case-1","input":"hello","expected":"neutral"}',
        encoding="utf-8",
    )
    benchmark_path = benchmark_directory / "benchmark.yaml"
    document = valid_benchmark_document()
    document["dataset"] = "data/cases.jsonl"
    benchmark_path.write_text(yaml.safe_dump(document), encoding="utf-8")
    other_directory = tmp_path / "elsewhere"
    other_directory.mkdir()
    monkeypatch.chdir(other_directory)

    benchmark = load_benchmark(benchmark_path)
    cases = load_dataset(Path(benchmark.dataset))

    assert Path(benchmark.dataset) == dataset_path.resolve()
    assert cases[0].id == "case-1"


def test_load_benchmark_preserves_absolute_dataset_path(tmp_path: Path) -> None:
    dataset_path = tmp_path / "cases.jsonl"
    benchmark_path = tmp_path / "benchmark.yaml"
    document = valid_benchmark_document()
    document["dataset"] = str(dataset_path)
    benchmark_path.write_text(yaml.safe_dump(document), encoding="utf-8")

    benchmark = load_benchmark(benchmark_path)

    assert Path(benchmark.dataset) == dataset_path.resolve()


def test_load_dataset_returns_valid_cases(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.jsonl"

    dataset_path.write_text(
        '{"id":"case-001","input":"It arrived.","expected":"neutral"}\n'
        '{"id":"case-002","input":"I love it.","expected":"positive"}',
        encoding="utf-8",
    )

    cases = load_dataset(dataset_path)

    assert len(cases) == 2

    assert cases[0].id == "case-001"
    assert cases[0].input == "It arrived."
    assert cases[0].expected == "neutral"

    assert cases[1].id == "case-002"
    assert cases[1].input == "I love it."
    assert cases[1].expected == "positive"


def test_numeric_tolerance_configuration_and_dataset_are_validated(
    tmp_path: Path,
) -> None:
    document = valid_benchmark_document()
    document["scorer"] = {
        "type": "numeric_tolerance",
        "absolute_tolerance": 0.1,
        "relative_tolerance": 0.01,
    }
    benchmark = BenchmarkSpec.model_validate(document)
    dataset_path = tmp_path / "numeric.jsonl"
    dataset_path.write_text(
        '{"id":"integer","input":"one","expected":10}\n'
        '{"id":"float","input":"two","expected":2.5}\n',
        encoding="utf-8",
    )

    cases = load_dataset(dataset_path, benchmark.scorer)

    assert isinstance(benchmark.scorer, NumericToleranceScorerConfig)
    assert [case.expected for case in cases] == [10, 2.5]


@pytest.mark.parametrize(
    "scorer",
    [
        {
            "type": "numeric_tolerance",
            "absolute_tolerance": -0.1,
            "relative_tolerance": 0.0,
        },
        {
            "type": "numeric_tolerance",
            "absolute_tolerance": 0.0,
            "relative_tolerance": -0.1,
        },
        {
            "type": "numeric_tolerance",
            "absolute_tolerance": float("inf"),
            "relative_tolerance": 0.0,
        },
    ],
)
def test_numeric_tolerance_rejects_invalid_tolerances(
    scorer: dict[str, object],
) -> None:
    document = valid_benchmark_document()
    document["scorer"] = scorer

    with pytest.raises(ValidationError):
        BenchmarkSpec.model_validate(document)


@pytest.mark.parametrize(
    "expected",
    [
        '"10"',
        "true",
        "NaN",
        "Infinity",
    ],
)
def test_numeric_dataset_rejects_non_numeric_or_nonfinite_expectations(
    tmp_path: Path,
    expected: str,
) -> None:
    dataset_path = tmp_path / "numeric.jsonl"
    dataset_path.write_text(
        f'{{"id":"case","input":"value","expected":{expected}}}\n',
        encoding="utf-8",
    )
    scorer = NumericToleranceScorerConfig(
        type="numeric_tolerance",
        absolute_tolerance=0,
        relative_tolerance=0,
    )

    with pytest.raises((ValidationError, ValueError)):
        load_dataset(dataset_path, scorer)


def test_classification_dataset_still_requires_string_expectations(
    tmp_path: Path,
) -> None:
    dataset_path = tmp_path / "classification.jsonl"
    dataset_path.write_text(
        '{"id":"case","input":"value","expected":1}\n', encoding="utf-8"
    )

    with pytest.raises(ValueError, match="string expectation"):
        load_dataset(dataset_path)


def test_regex_dataset_compiles_all_non_empty_string_expectations(
    tmp_path: Path,
) -> None:
    dataset_path = tmp_path / "regex.jsonl"
    dataset_path.write_text(
        '{"id":"one","input":"value","expected":"^yes$"}\n'
        '{"id":"two","input":"value","expected":"no|maybe"}\n',
        encoding="utf-8",
    )
    scorer = RegexScorerConfig(type="regex")

    cases = load_dataset(dataset_path, scorer)

    assert [case.expected for case in cases] == ["^yes$", "no|maybe"]


@pytest.mark.parametrize("expected", ['"("', "1", "true", '""'])
def test_regex_dataset_rejects_invalid_expectations(
    tmp_path: Path,
    expected: str,
) -> None:
    dataset_path = tmp_path / "regex.jsonl"
    dataset_path.write_text(
        f'{{"id":"case","input":"value","expected":{expected}}}\n',
        encoding="utf-8",
    )

    with pytest.raises((ValidationError, ValueError)):
        load_dataset(dataset_path, RegexScorerConfig(type="regex"))


@pytest.mark.parametrize(
    "document",
    [
        '{"input":"I love it.","expected":"positive"}',
        '{"id":"case-001","expected":"positive"}',
        '{"id":"case-001","input":"I love it."}',
        '{"id":"case-001","input":"","expected":"positive"}',
        '{"id":"case-001","input":"I love it.","expected":""}',
    ],
)
def test_load_dataset_rejects_malformed_cases(
    tmp_path: Path,
    document: str,
) -> None:
    dataset_path = tmp_path / "dataset.jsonl"
    dataset_path.write_text(document, encoding="utf-8")

    with pytest.raises(ValidationError):
        load_dataset(dataset_path)


def test_load_dataset_rejects_duplicate_case_ids(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.jsonl"
    dataset_path.write_text(
        '{"id":"case-001","input":"First","expected":"yes"}\n'
        '{"id":"case-001","input":"Second","expected":"no"}',
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_dataset(dataset_path)
