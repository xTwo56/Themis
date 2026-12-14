import pytest
from pydantic import ValidationError

from themis.backend import (
    BackendCapabilities,
    BackendIdentity,
    GenerationRequest,
    GenerationResponse,
)
from themis.config import BenchmarkCase, BenchmarkSpec
from themis.runner import execute_benchmark
from themis.scoring import (
    ExactMatchScorer,
    ScorerCapabilities,
    ScoreResult,
    ScorerIdentity,
    create_scorer,
    score_classification_response,
)


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        ("Negative\n", "negative"),
        ("  POSITIVE ", "positive"),
        ("STRASSE", "straße"),
    ],
)
def test_score_classification_normalizes_whitespace_and_case(
    actual: str,
    expected: str,
) -> None:
    assert score_classification_response(actual, expected)


def test_score_classification_rejects_incorrect_response() -> None:
    assert not score_classification_response("positive", "negative")


def test_score_classification_rejects_verbose_response() -> None:
    assert not score_classification_response("The answer is negative", "negative")


def test_exact_match_scorer_exposes_identity_capabilities_and_numeric_result() -> None:
    scorer = ExactMatchScorer()

    assert scorer.identity == ScorerIdentity(name="exact_match", version="1")
    assert scorer.capabilities == ScorerCapabilities(
        numeric_score=True,
        pass_fail=True,
        details=False,
    )
    assert scorer.score(" Negative\n", "negative") == ScoreResult(
        score=1.0,
        passed=True,
    )
    assert scorer.score("positive", "negative") == ScoreResult(
        score=0.0,
        passed=False,
    )


def test_scorer_factory_maps_classification_and_rejects_unknown_types() -> None:
    assert isinstance(create_scorer("classification"), ExactMatchScorer)

    with pytest.raises(ValueError, match="unknown scorer type"):
        create_scorer("semantic")


class BackendDouble:
    @property
    def identity(self) -> BackendIdentity:
        return BackendIdentity(name="test")

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            buffered_generation=True,
            streaming_generation=False,
            warm_up=False,
            unload=True,
            cold_requests=True,
            resident_requests=False,
        )

    def health_check(self) -> BackendIdentity:
        return self.identity

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        return GenerationResponse(text="negative", raw_response={})

    def generate_stream(self, request: GenerationRequest) -> None:
        raise NotImplementedError

    def warm_up(self, request: GenerationRequest) -> None:
        raise NotImplementedError

    def unload(self, model_name: str) -> None:
        return None


class InjectedScorer:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    @property
    def identity(self) -> ScorerIdentity:
        return ScorerIdentity(name="injected")

    @property
    def capabilities(self) -> ScorerCapabilities:
        return ScorerCapabilities(numeric_score=True, pass_fail=True, details=True)

    def score(self, actual: str, expected: str) -> ScoreResult:
        self.calls.append((actual, expected))
        return ScoreResult(score=0.25, passed=False, details={"injected": True})


def benchmark_document() -> dict[str, object]:
    return {
        "name": "scoring-test",
        "models": ["model-a", "model-b"],
        "prompt_template": "Classify: {input}",
        "generation": {
            "temperature": 0.0,
            "max_output_tokens": 8,
            "context_length": 1024,
        },
        "execution": {"warmup_runs": 0, "repetitions": 1, "mode": "cold"},
        "dataset": "/tmp/cases.jsonl",
        "scorer": "classification",
    }


def test_runner_uses_injected_scorer_without_changing_exported_measurements() -> None:
    benchmark = BenchmarkSpec.model_validate(benchmark_document())
    scorer = InjectedScorer()

    measurements = execute_benchmark(
        BackendDouble(),
        benchmark,
        [BenchmarkCase(id="one", input="text", expected="negative")],
        scorer=scorer,
    )

    assert scorer.calls == [("negative", "negative")] * 2
    assert [measurement.is_correct for measurement in measurements] == [False, False]
    assert "score" not in measurements[0].model_dump()
    assert "details" not in measurements[0].model_dump()


def test_configuration_rejects_unknown_scorer_type() -> None:
    document = benchmark_document()
    document["scorer"] = "semantic"

    with pytest.raises(ValidationError):
        BenchmarkSpec.model_validate(document)
