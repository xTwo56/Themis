import json

import pytest
from pydantic import ValidationError

from themis.bundle import BenchmarkBundle


def bundle_document() -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "bundle_id": "sentiment-v1",
        "name": "portable-sentiment",
        "models": ["model-b", "model-a"],
        "prompt_template": "Classify: {input}",
        "generation": {
            "temperature": 0.0,
            "max_output_tokens": 8,
            "context_length": 2048,
        },
        "execution": {
            "warmup_runs": 1,
            "repetitions": 2,
            "mode": "warm",
            "client_concurrency": 1,
        },
        "response_mode": "streaming",
        "resources": {
            "enabled": True,
            "sample_interval_seconds": 0.5,
            "gpu_provider": "auto",
        },
        "backend_requirement": {
            "availability": "required",
            "type": "ollama",
            "capabilities": {
                "streaming": "required",
                "warm_up": "required",
                "model_unload": "optional",
                "backend_timings": "optional",
            },
        },
        "scorer_requirement": {
            "availability": "required",
            "configuration": "classification",
        },
        "dataset": [
            {"id": "case-2", "input": "Second", "expected": "negative"},
            {"id": "case-1", "input": "First", "expected": "positive"},
        ],
        "dataset_fingerprint": "a" * 64,
    }


def test_bundle_validates_and_preserves_declared_order() -> None:
    bundle = BenchmarkBundle.model_validate(bundle_document())

    assert bundle.models == ["model-b", "model-a"]
    assert [case.id for case in bundle.dataset.root] == ["case-2", "case-1"]
    assert bundle.backend_requirement.type == "ollama"
    assert bundle.scorer_requirement.configuration == "classification"


def test_bundle_json_round_trip_is_deterministic() -> None:
    bundle = BenchmarkBundle.model_validate(bundle_document())

    encoded = bundle.model_dump_json()
    decoded = BenchmarkBundle.model_validate_json(encoded)

    assert decoded == bundle
    assert decoded.model_dump_json() == encoded
    assert json.loads(encoded)["dataset"][0]["id"] == "case-2"


def test_bundle_contains_no_machine_specific_connection_state() -> None:
    document = bundle_document()
    document["dataset_path"] = "/private/cases.jsonl"

    with pytest.raises(ValidationError, match="dataset_path"):
        BenchmarkBundle.model_validate(document)

    document = bundle_document()
    backend = document["backend_requirement"]
    assert isinstance(backend, dict)
    backend["base_url"] = "http://localhost:11434"
    backend["api_key"] = "secret"
    with pytest.raises(ValidationError):
        BenchmarkBundle.model_validate(document)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", "1"),
        ("schema_version", "2.0"),
        ("bundle_id", "contains spaces"),
        ("dataset_fingerprint", "abc"),
        ("dataset_fingerprint", "A" * 64),
        ("dataset_fingerprint", "g" * 64),
    ],
)
def test_bundle_rejects_malformed_identity_version_and_fingerprint(
    field: str,
    value: str,
) -> None:
    document = bundle_document()
    document[field] = value

    with pytest.raises(ValidationError):
        BenchmarkBundle.model_validate(document)


def test_bundle_rejects_empty_dataset_and_duplicate_case_ids() -> None:
    empty = bundle_document()
    empty["dataset"] = []
    with pytest.raises(ValidationError, match="must not be empty"):
        BenchmarkBundle.model_validate(empty)

    duplicate = bundle_document()
    duplicate["dataset"] = [
        {"id": "same", "input": "First", "expected": "yes"},
        {"id": "same", "input": "Second", "expected": "no"},
    ]
    with pytest.raises(ValidationError, match="case IDs must be unique"):
        BenchmarkBundle.model_validate(duplicate)


def test_bundle_reuses_execution_and_dataset_validation() -> None:
    invalid_execution = bundle_document()
    execution = invalid_execution["execution"]
    assert isinstance(execution, dict)
    execution["warmup_runs"] = 0
    with pytest.raises(ValidationError, match="requires at least one warm-up"):
        BenchmarkBundle.model_validate(invalid_execution)

    invalid_case = bundle_document()
    invalid_case["dataset"] = [{"id": "case", "input": "", "expected": "yes"}]
    with pytest.raises(ValidationError):
        BenchmarkBundle.model_validate(invalid_case)


def test_bundle_validates_dataset_against_scorer_requirement() -> None:
    numeric = bundle_document()
    numeric["scorer_requirement"] = {
        "availability": "required",
        "configuration": {
            "type": "numeric_tolerance",
            "absolute_tolerance": 0.1,
            "relative_tolerance": 0.0,
        },
    }
    with pytest.raises(ValidationError, match="numeric dataset expectations"):
        BenchmarkBundle.model_validate(numeric)

    malformed_regex = bundle_document()
    malformed_regex["scorer_requirement"] = {
        "availability": "required",
        "configuration": {"type": "regex"},
    }
    malformed_regex["dataset"] = [{"id": "case", "input": "value", "expected": "("}]
    with pytest.raises(ValidationError, match="invalid regex expectation"):
        BenchmarkBundle.model_validate(malformed_regex)


def test_bundle_represents_unavailable_and_unsupported_requirements() -> None:
    document = bundle_document()
    document["backend_requirement"] = {
        "availability": "unavailable",
        "type": None,
        "capabilities": {
            "streaming": "unavailable",
            "warm_up": "unavailable",
            "model_unload": "unavailable",
            "backend_timings": "unavailable",
        },
    }
    document["scorer_requirement"] = {
        "availability": "unsupported",
        "configuration": None,
    }

    bundle = BenchmarkBundle.model_validate(document)

    assert bundle.backend_requirement.availability == "unavailable"
    assert bundle.scorer_requirement.availability == "unsupported"


def test_requirement_availability_is_internally_consistent() -> None:
    missing_backend = bundle_document()
    backend = missing_backend["backend_requirement"]
    assert isinstance(backend, dict)
    backend["type"] = None
    with pytest.raises(ValidationError, match="must declare its type"):
        BenchmarkBundle.model_validate(missing_backend)

    unavailable_scorer = bundle_document()
    scorer = unavailable_scorer["scorer_requirement"]
    assert isinstance(scorer, dict)
    scorer["availability"] = "unavailable"
    with pytest.raises(ValidationError, match="cannot include configuration"):
        BenchmarkBundle.model_validate(unavailable_scorer)
