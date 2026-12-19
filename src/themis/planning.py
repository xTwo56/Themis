"""Deterministic, offline planning for validated parameter sweeps."""

import json
from hashlib import sha256
from itertools import product
from math import prod

from pydantic import Field, ValidationError

from themis.config import (
    BenchmarkDataset,
    BenchmarkSpec,
    CandidateBenchmarkSpec,
    LoadedSweep,
    StrictModel,
)
from themis.persistence import dataset_fingerprint
from themis.workload import load_cases, validate_context

# File-backed sweeps retain their original single-dataset representation.
SweepDatasets = BenchmarkDataset | dict[str, BenchmarkDataset]


class ExperimentCandidate(StrictModel):
    candidate_id: str
    parameters: dict[str, str | int | float]
    benchmark: CandidateBenchmarkSpec
    measured_trial_count: int = Field(ge=0)
    dataset_fingerprint: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$", exclude_if=lambda v: v is None
    )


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
        name = name.split(".")[-1]
        if name == "model":
            document["models"] = [value]
        elif name == "target_input_tokens":
            document["workload"][name] = value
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


def prepare_sweep(sweep: LoadedSweep) -> tuple[ExperimentPlan, SweepDatasets]:
    """Keep one validated dataset per distinct workload, independent of other axes."""
    count = prod(len(parameter.values) for parameter in sweep.parameters)
    if count > sweep.max_candidates:
        raise ValueError(
            f"sweep has {count} candidates, exceeding max_candidates={sweep.max_candidates}"
        )

    base = sweep.base_benchmark
    datasets: dict[str, BenchmarkDataset] = {}
    fingerprints: dict[str, str] = {}
    names = [parameter.name for parameter in sweep.parameters]
    candidates = []
    for values in product(*(parameter.values for parameter in sweep.parameters)):
        parameters = dict(zip(names, values, strict=True))
        benchmark = _derive_benchmark(base, parameters)
        workload = benchmark.workload
        key = workload.model_dump_json() if workload else "dataset"
        try:
            if key not in fingerprints:
                dataset = BenchmarkDataset(load_cases(benchmark))
                fingerprint = dataset_fingerprint(dataset)
                datasets[fingerprint] = dataset
                fingerprints[key] = fingerprint
            else:
                fingerprint = fingerprints[key]
                dataset = datasets[fingerprint]
                validate_context(benchmark, dataset.root)
        except ValueError as error:
            raise ValueError(f"invalid candidate {parameters}: {error}") from error
        execution = benchmark.execution
        trials = (
            len(benchmark.models)
            * len(execution.resolved_client_concurrency_levels)
            * len(dataset.root)
            * execution.repetitions
        )
        candidates.append(
            ExperimentCandidate(
                candidate_id=candidate_id(benchmark, fingerprint),
                dataset_fingerprint=fingerprint if workload else None,
                parameters=parameters,
                benchmark=benchmark,
                measured_trial_count=trials,
            )
        )
    inputs = datasets if base.workload else datasets[fingerprints["dataset"]]
    return ExperimentPlan(candidates=candidates), inputs
