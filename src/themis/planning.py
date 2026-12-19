"""Deterministic, offline planning for validated parameter sweeps."""

import json
from hashlib import sha256
from itertools import product
from math import prod
from pathlib import Path

from pydantic import Field, ValidationError

from themis.config import (
    BenchmarkDataset,
    BenchmarkSpec,
    CandidateBenchmarkSpec,
    LoadedSweep,
    StrictModel,
    load_dataset,
)
from themis.persistence import dataset_fingerprint


class ExperimentCandidate(StrictModel):
    candidate_id: str
    parameters: dict[str, str | int | float]
    benchmark: CandidateBenchmarkSpec
    measured_trial_count: int = Field(ge=0)


class ExperimentPlan(StrictModel):
    candidates: list[ExperimentCandidate] = Field(min_length=1)

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)

    @property
    def total_measured_trials(self) -> int:
        return sum(candidate.measured_trial_count for candidate in self.candidates)


def candidate_id(benchmark: BenchmarkSpec, fingerprint: str) -> str:
    # Identify the effective workload, independent of its path and product position.
    document = benchmark.model_dump(mode="json", exclude={"dataset"})
    document["dataset_fingerprint"] = fingerprint
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def _derive_benchmark(
    base: BenchmarkSpec, parameters: dict[str, str | int | float]
) -> CandidateBenchmarkSpec:
    # A fresh document isolates nested settings and runs all inherited validators.
    document = base.model_dump()
    for name, value in parameters.items():
        if name == "model":
            document["models"] = [value]
        elif name in ("client_concurrency", "request_rate_per_second"):
            document["execution"][name] = value
        else:
            document["generation"][name] = value
    try:
        return CandidateBenchmarkSpec.model_validate(document)
    except ValidationError as error:
        raise ValueError(f"invalid candidate {parameters}: {error}") from error


def plan_sweep(sweep: LoadedSweep) -> ExperimentPlan:
    """Expand in declaration order, varying the last parameter fastest."""
    plan, _ = prepare_sweep(sweep)
    return plan


def prepare_sweep(sweep: LoadedSweep) -> tuple[ExperimentPlan, BenchmarkDataset]:
    """Keep the exact dataset used to validate and identify every candidate."""
    count = prod(len(parameter.values) for parameter in sweep.parameters)
    if count > sweep.max_candidates:
        raise ValueError(
            f"sweep has {count} candidates, exceeding max_candidates={sweep.max_candidates}"
        )

    base = sweep.base_benchmark
    cases = load_dataset(Path(base.dataset), base.scorer)
    dataset = BenchmarkDataset(cases)
    fingerprint = dataset_fingerprint(dataset)
    names = [parameter.name for parameter in sweep.parameters]
    candidates = []
    for values in product(*(parameter.values for parameter in sweep.parameters)):
        parameters = dict(zip(names, values, strict=True))
        benchmark = _derive_benchmark(base, parameters)
        execution = benchmark.execution
        trials = (
            len(benchmark.models)
            * len(execution.resolved_client_concurrency_levels)
            * len(cases)
            * execution.repetitions
        )
        candidates.append(
            ExperimentCandidate(
                candidate_id=candidate_id(benchmark, fingerprint),
                parameters=parameters,
                benchmark=benchmark,
                measured_trial_count=trials,
            )
        )
    return ExperimentPlan(candidates=candidates), dataset
