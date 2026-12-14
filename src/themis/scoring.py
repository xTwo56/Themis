import math
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from pydantic import Field

from themis.config import NumericToleranceScorerConfig, ScorerConfig, StrictModel

ExpectedValue = str | int | float


class ScorerIdentity(StrictModel):
    name: str = Field(min_length=1)
    version: str | None = None


class ScorerCapabilities(StrictModel):
    numeric_score: bool
    pass_fail: bool
    details: bool


class ScoreResult(StrictModel):
    score: float
    passed: bool
    details: dict[str, Any] | None = None


@runtime_checkable
class Scorer(Protocol):
    @property
    def identity(self) -> ScorerIdentity: ...

    @property
    def capabilities(self) -> ScorerCapabilities: ...

    def score(self, actual: str, expected: ExpectedValue) -> ScoreResult: ...


class ExactMatchScorer:
    @property
    def identity(self) -> ScorerIdentity:
        return ScorerIdentity(name="exact_match", version="1")

    @property
    def capabilities(self) -> ScorerCapabilities:
        return ScorerCapabilities(
            numeric_score=True,
            pass_fail=True,
            details=False,
        )

    def score(self, actual: str, expected: ExpectedValue) -> ScoreResult:
        if not isinstance(expected, str):
            raise TypeError("exact-match scoring requires a string expectation")
        passed = actual.strip().casefold() == expected.strip().casefold()
        return ScoreResult(score=1.0 if passed else 0.0, passed=passed)


class NumericToleranceScorer:
    def __init__(self, absolute_tolerance: float, relative_tolerance: float) -> None:
        self._absolute_tolerance = absolute_tolerance
        self._relative_tolerance = relative_tolerance

    @property
    def identity(self) -> ScorerIdentity:
        return ScorerIdentity(name="numeric_tolerance", version="1")

    @property
    def capabilities(self) -> ScorerCapabilities:
        return ScorerCapabilities(
            numeric_score=True,
            pass_fail=True,
            details=True,
        )

    def score(self, actual: str, expected: ExpectedValue) -> ScoreResult:
        if isinstance(expected, bool) or not isinstance(expected, int | float):
            raise TypeError("numeric-tolerance scoring requires a numeric expectation")
        expected_value = float(expected)
        if not math.isfinite(expected_value):
            raise ValueError("numeric expectation must be finite")

        try:
            parsed_value = float(actual.strip())
        except ValueError:
            return self._parse_failure(expected_value, "response is not a number")
        if not math.isfinite(parsed_value):
            return self._parse_failure(expected_value, "response is not finite")

        absolute_error = abs(parsed_value - expected_value)
        effective_tolerance = max(
            self._absolute_tolerance,
            self._relative_tolerance * max(abs(parsed_value), abs(expected_value)),
        )
        passed = absolute_error <= effective_tolerance
        return ScoreResult(
            score=1.0 if passed else 0.0,
            passed=passed,
            details={
                "parsed_value": parsed_value,
                "expected_value": expected_value,
                "absolute_error": absolute_error,
                "effective_tolerance": effective_tolerance,
                "parse_error": None,
            },
        )

    @staticmethod
    def _parse_failure(expected_value: float, message: str) -> ScoreResult:
        return ScoreResult(
            score=0.0,
            passed=False,
            details={
                "parsed_value": None,
                "expected_value": expected_value,
                "absolute_error": None,
                "effective_tolerance": None,
                "parse_error": message,
            },
        )


ScorerFactory = Callable[[ScorerConfig], Scorer]
SCORER_REGISTRY: dict[str, ScorerFactory] = {
    "classification": lambda config: ExactMatchScorer(),
    "numeric_tolerance": lambda config: (
        NumericToleranceScorer(
            absolute_tolerance=config.absolute_tolerance,
            relative_tolerance=config.relative_tolerance,
        )
        if isinstance(config, NumericToleranceScorerConfig)
        else _invalid_numeric_config()
    ),
}


def create_scorer(config: ScorerConfig | str) -> Scorer:
    scorer_type = config if isinstance(config, str) else config.type
    try:
        factory = SCORER_REGISTRY[scorer_type]
    except KeyError as error:
        raise ValueError(f"unknown scorer type: {scorer_type}") from error
    return factory(config)


def _invalid_numeric_config() -> Scorer:
    raise TypeError("numeric_tolerance scorer configuration is required")


def score_classification_response(actual: str, expected: str) -> bool:
    """Compatibility wrapper for the original classification scoring function."""
    return ExactMatchScorer().score(actual, expected).passed
