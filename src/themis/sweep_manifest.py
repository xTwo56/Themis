"""Persisted sweep plan and child-run identity checks shared by resume and reporting."""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from themis.config import BenchmarkDataset, StrictModel
from themis.persistence import RunManifest, dataset_fingerprint, load_run_manifest
from themis.planning import ExperimentCandidate, candidate_id

SweepStatus = Literal["running", "interrupted", "completed", "failed"]
SWEEP_MANIFEST = "sweep.json"


class CandidateRun(ExperimentCandidate):
    # The run ID is also the relative directory name, reserved before execution.
    run_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    status: SweepStatus | Literal["pending"] = "pending"


class SweepManifest(StrictModel):
    schema_version: Literal["1.0"]
    sweep_id: str
    status: SweepStatus
    dataset: BenchmarkDataset
    candidates: list[CandidateRun] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_plan(self) -> Self:
        if len({c.run_id for c in self.candidates}) != len(self.candidates):
            raise ValueError("duplicate sweep run ID")
        if len({c.candidate_id for c in self.candidates}) != len(self.candidates):
            raise ValueError("duplicate sweep candidate ID")
        fingerprint = dataset_fingerprint(self.dataset)
        for candidate in self.candidates:
            spec = candidate.benchmark
            if candidate_id(spec, fingerprint) != candidate.candidate_id:
                raise ValueError(
                    "sweep configuration or dataset does not match candidate ID"
                )
            if spec.execution.client_concurrency_levels is not None:
                raise ValueError("a sweep cannot nest client_concurrency_levels")
            trials = (
                len(spec.models) * len(self.dataset.root) * spec.execution.repetitions
            )
            if candidate.measured_trial_count != trials:
                raise ValueError("sweep candidate trial count does not match its plan")
        return self


def load_sweep_manifest(directory: Path) -> SweepManifest:
    return SweepManifest.model_validate_json((directory / SWEEP_MANIFEST).read_bytes())


def load_candidate_manifest(
    directory: Path, candidate: CandidateRun, fingerprint: str
) -> RunManifest:
    child = load_run_manifest(directory / candidate.run_id / "manifest.json")
    if (
        child.run_id != candidate.run_id
        or child.benchmark_spec.model_dump() != candidate.benchmark.model_dump()
        or child.dataset_fingerprint != fingerprint
        or dataset_fingerprint(child.dataset) != fingerprint
    ):
        raise ValueError(f"run {candidate.run_id} does not match its sweep candidate")
    return child
