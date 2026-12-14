from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from themis.backend import (
    BackendCapabilities,
    BackendIdentity,
    GenerationRequest,
    GenerationResponse,
)
from themis.config import (
    BenchmarkCase,
    BenchmarkSpec,
    NumericToleranceScorerConfig,
    RegexScorerConfig,
)
from themis.runner import BenchmarkResult, aggregate_quality, execute_benchmark
from themis.scoring import (
    ExactMatchScorer,
    NumericToleranceScorer,
    RegexScorer,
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


def test_numeric_tolerance_uses_absolute_and_relative_tolerance_formula() -> None:
    absolute = NumericToleranceScorer(
        absolute_tolerance=0.1,
        relative_tolerance=0.0,
    ).score(" 10.05 ", 10)
    relative = NumericToleranceScorer(
        absolute_tolerance=0.0,
        relative_tolerance=0.1,
    ).score("110", 100)

    assert absolute.passed is True
    assert absolute.details == {
        "parsed_value": 10.05,
        "expected_value": 10.0,
        "absolute_error": pytest.approx(0.05),
        "effective_tolerance": 0.1,
        "parse_error": None,
    }
    assert relative.passed is True
    assert relative.details is not None
    assert relative.details["absolute_error"] == 10
    assert relative.details["effective_tolerance"] == 11


@pytest.mark.parametrize(
    ("response", "parse_error"),
    [
        ("The answer is 10", "not a number"),
        ("10 units", "not a number"),
        ("", "not a number"),
        ("NaN", "not finite"),
        ("inf", "not finite"),
        ("-Infinity", "not finite"),
    ],
)
def test_numeric_tolerance_requires_one_complete_finite_number(
    response: str,
    parse_error: str,
) -> None:
    result = NumericToleranceScorer(absolute_tolerance=1, relative_tolerance=0).score(
        response, 10
    )

    assert result.score == 0
    assert result.passed is False
    assert result.details == {
        "parsed_value": None,
        "expected_value": 10.0,
        "absolute_error": None,
        "effective_tolerance": None,
        "parse_error": f"response is {parse_error}",
    }


def test_numeric_tolerance_factory_uses_configured_values() -> None:
    scorer = create_scorer(
        NumericToleranceScorerConfig(
            type="numeric_tolerance",
            absolute_tolerance=0.25,
            relative_tolerance=0.0,
        )
    )

    assert isinstance(scorer, NumericToleranceScorer)
    assert scorer.score("1.25", 1).passed is True
    assert scorer.score("1.251", 1).passed is False


def test_numeric_tolerance_rejects_non_numeric_expectation() -> None:
    scorer = NumericToleranceScorer(absolute_tolerance=0, relative_tolerance=0)

    with pytest.raises(TypeError, match="numeric expectation"):
        scorer.score("1", True)
    with pytest.raises(TypeError, match="numeric expectation"):
        scorer.score("1", "1")


def test_regex_fullmatch_trims_response_and_returns_match_details() -> None:
    result = RegexScorer().score("  answer-42\n", r"answer-\d+")

    assert result == ScoreResult(
        score=1.0,
        passed=True,
        details={
            "pattern": r"answer-\d+",
            "mode": "fullmatch",
            "ignore_case": False,
            "timeout_seconds": 0.1,
            "trim_response": True,
            "matched_span": [0, 9],
            "matched_text": "answer-42",
            "timed_out": False,
            "mismatch": False,
        },
    )


def test_regex_search_ignore_case_and_optional_trimming() -> None:
    search = RegexScorer(mode="search", ignore_case=True).score(
        "prefix YES suffix", "yes"
    )
    untrimmed = RegexScorer(trim_response=False).score(" yes ", "yes")

    assert search.passed is True
    assert search.details is not None
    assert search.details["matched_span"] == [7, 10]
    assert search.details["matched_text"] == "YES"
    assert untrimmed.passed is False
    assert untrimmed.details is not None
    assert untrimmed.details["mismatch"] is True


def test_regex_mismatch_and_timeout_are_failed_scores() -> None:
    mismatch = RegexScorer().score("no", "yes")
    timed_out = RegexScorer(timeout_seconds=1e-9).score("a" * 10_000 + "!", r"(a+)+$")

    assert mismatch.passed is False
    assert mismatch.details is not None
    assert mismatch.details["mismatch"] is True
    assert timed_out.score == 0.0
    assert timed_out.passed is False
    assert timed_out.details is not None
    assert timed_out.details["timed_out"] is True


def test_regex_factory_precompiles_all_patterns() -> None:
    config = RegexScorerConfig(type="regex", mode="search", ignore_case=True)

    scorer = create_scorer(config, expected_values=["yes", "no"])

    assert isinstance(scorer, RegexScorer)
    assert scorer.score("MAYBE YES", "yes").passed is True
    with pytest.raises(ValueError, match="invalid regex expectation"):
        create_scorer(config, expected_values=["valid", "("])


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


def test_runner_uses_injected_scorer_and_persists_normalized_result() -> None:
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
    assert measurements[0].score == 0.25
    assert measurements[0].scorer_identity.name == "injected"
    assert measurements[0].score_details == {"injected": True}


def test_runner_resolves_numeric_scorer_and_persists_details() -> None:
    class NumericBackend(BackendDouble):
        def generate(self, request: GenerationRequest) -> GenerationResponse:
            return GenerationResponse(text="10.1", raw_response={"response": "10.1"})

    document = benchmark_document()
    document["scorer"] = {
        "type": "numeric_tolerance",
        "absolute_tolerance": 0.2,
        "relative_tolerance": 0.0,
    }
    benchmark = BenchmarkSpec.model_validate(document)

    measurements = execute_benchmark(
        NumericBackend(),
        benchmark,
        [BenchmarkCase(id="one", input="value", expected=10)],
    )

    assert all(measurement.is_correct for measurement in measurements)
    assert all(measurement.score == 1.0 for measurement in measurements)
    assert all(
        measurement.scorer_identity.name == "numeric_tolerance"
        for measurement in measurements
    )
    assert measurements[0].score_details == {
        "parsed_value": 10.1,
        "expected_value": 10.0,
        "absolute_error": pytest.approx(0.1),
        "effective_tolerance": 0.2,
        "parse_error": None,
    }

    timestamp = datetime.now(UTC)
    result = BenchmarkResult(
        schema_version="1.0",
        started_at=timestamp,
        ended_at=timestamp,
        benchmark_spec=benchmark,
        cases=[BenchmarkCase(id="one", input="value", expected=10)],
        measurements=measurements,
        quality_summaries=aggregate_quality(measurements),
        performance_summaries=[],
    )
    round_trip = BenchmarkResult.model_validate_json(result.model_dump_json())

    assert round_trip.measurements[0].scorer_identity.name == "numeric_tolerance"
    assert round_trip.measurements[0].score_details == measurements[0].score_details
    assert round_trip.quality_summaries[0].mean_absolute_error == pytest.approx(0.1)


def test_runner_precompiles_regex_patterns_before_inference() -> None:
    document = benchmark_document()
    document["scorer"] = {"type": "regex"}
    benchmark = BenchmarkSpec.model_validate(document)

    class TrackingBackend(BackendDouble):
        def __init__(self) -> None:
            self.generate_calls = 0
            self.unload_calls = 0

        def generate(self, request: GenerationRequest) -> GenerationResponse:
            self.generate_calls += 1
            return super().generate(request)

        def unload(self, model_name: str) -> None:
            self.unload_calls += 1

    backend = TrackingBackend()

    with pytest.raises(ValueError, match="invalid regex expectation"):
        execute_benchmark(
            backend,
            benchmark,
            [BenchmarkCase(id="one", input="value", expected="(")],
        )

    assert backend.generate_calls == 0
    assert backend.unload_calls == 0


def test_runner_persists_regex_configuration_and_match_details() -> None:
    document = benchmark_document()
    document["scorer"] = {
        "type": "regex",
        "mode": "search",
        "ignore_case": True,
        "timeout_seconds": 0.25,
        "trim_response": False,
    }
    benchmark = BenchmarkSpec.model_validate(document)

    measurements = execute_benchmark(
        BackendDouble(),
        benchmark,
        [BenchmarkCase(id="one", input="value", expected="NEG")],
    )

    assert all(measurement.is_correct for measurement in measurements)
    assert measurements[0].scorer_identity.name == "regex"
    assert measurements[0].score_details == {
        "pattern": "NEG",
        "mode": "search",
        "ignore_case": True,
        "timeout_seconds": 0.25,
        "trim_response": False,
        "matched_span": [0, 3],
        "matched_text": "neg",
        "timed_out": False,
        "mismatch": False,
    }

    timestamp = datetime.now(UTC)
    result = BenchmarkResult(
        schema_version="1.0",
        started_at=timestamp,
        ended_at=timestamp,
        benchmark_spec=benchmark,
        cases=[BenchmarkCase(id="one", input="value", expected="NEG")],
        measurements=measurements,
        quality_summaries=aggregate_quality(measurements),
        performance_summaries=[],
    )
    round_trip = BenchmarkResult.model_validate_json(result.model_dump_json())

    assert isinstance(round_trip.benchmark_spec.scorer, RegexScorerConfig)
    assert round_trip.measurements[0].score_details == measurements[0].score_details


def test_configuration_rejects_unknown_scorer_type() -> None:
    document = benchmark_document()
    document["scorer"] = "semantic"

    with pytest.raises(ValidationError):
        BenchmarkSpec.model_validate(document)
