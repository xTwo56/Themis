from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from pydantic import Field

from themis.config import StrictModel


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

    def score(self, actual: str, expected: str) -> ScoreResult: ...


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

    def score(self, actual: str, expected: str) -> ScoreResult:
        passed = actual.strip().casefold() == expected.strip().casefold()
        return ScoreResult(score=1.0 if passed else 0.0, passed=passed)


ScorerFactory = Callable[[], Scorer]
SCORER_REGISTRY: dict[str, ScorerFactory] = {
    "classification": ExactMatchScorer,
}


def create_scorer(scorer_type: str) -> Scorer:
    try:
        factory = SCORER_REGISTRY[scorer_type]
    except KeyError as error:
        raise ValueError(f"unknown scorer type: {scorer_type}") from error
    return factory()


def score_classification_response(actual: str, expected: str) -> bool:
    """Compatibility wrapper for the original classification scoring function."""
    return ExactMatchScorer().score(actual, expected).passed
