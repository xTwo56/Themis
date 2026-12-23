"""Persisted sweep plan and child-run identity checks shared by resume and reporting."""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from themis.config import BenchmarkDataset, StrictModel, SweepSelection
from themis.persistence import RunManifest, dataset_fingerprint, load_run_manifest
from themis.planning import ExperimentCandidate, SweepDatasets, candidate_id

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
    dataset: SweepDatasets
    selection: SweepSelection | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    candidates: list[CandidateRun] = Field(min_length=1)

    def dataset_for(self, candidate: CandidateRun) -> BenchmarkDataset:
        if isinstance(self.dataset, BenchmarkDataset):
            return self.dataset
        key = candidate.dataset_fingerprint
        if key is None or key not in self.dataset:
            raise ValueError("unknown synthetic dataset fingerprint")
        return self.dataset[key]

    @model_validator(mode="after")
    def validate_plan(self) -> Self:
        if len({c.run_id for c in self.candidates}) != len(self.candidates):
            raise ValueError("duplicate sweep run ID")
        if len({c.candidate_id for c in self.candidates}) != len(self.candidates):
            raise ValueError("duplicate sweep candidate ID")
        shared_fingerprint = None
        if isinstance(self.dataset, BenchmarkDataset):
            shared_fingerprint = dataset_fingerprint(self.dataset)
        else:
            for key, dataset in self.dataset.items():
                if dataset_fingerprint(dataset) != key:
                    raise ValueError("synthetic dataset fingerprint mismatch")
        for candidate in self.candidates:
            spec = candidate.benchmark
            if self.selection:
                self.selection.constraints.validate_metrics(spec)
            dataset = self.dataset_for(candidate)
            if spec.workload is None:
                if (
                    shared_fingerprint is None
                    or candidate.dataset_fingerprint is not None
                ):
                    raise ValueError("expected a shared file-backed dataset")
                fingerprint = shared_fingerprint
            else:
                if (
                    shared_fingerprint is not None
                    or candidate.dataset_fingerprint is None
                ):
                    raise ValueError("expected a fingerprinted synthetic dataset")
                if len(dataset.root) != spec.workload.case_count:
                    raise ValueError("synthetic case count does not match its workload")
                fingerprint = candidate.dataset_fingerprint
            if candidate_id(spec, fingerprint) != candidate.candidate_id:
                raise ValueError(
                    "sweep configuration or dataset does not match candidate ID"
                )
            if spec.execution.client_concurrency_levels is not None:
                raise ValueError("a sweep cannot nest client_concurrency_levels")
            trials = len(spec.models) * len(dataset.root) * spec.execution.repetitions
            if candidate.measured_trial_count != trials:
                raise ValueError("sweep candidate trial count does not match its plan")
        return self


def load_sweep_manifest(directory: Path) -> SweepManifest:
    return SweepManifest.model_validate_json((directory / SWEEP_MANIFEST).read_bytes())


def load_candidate_manifest(
    directory: Path, candidate: CandidateRun, dataset: BenchmarkDataset
) -> RunManifest:
    child = load_run_manifest(directory / candidate.run_id / "manifest.json")
    if (
        child.run_id != candidate.run_id
        or child.benchmark_spec.model_dump() != candidate.benchmark.model_dump()
        or child.dataset_fingerprint != dataset_fingerprint(child.dataset)
        or child.dataset != dataset
    ):
        raise ValueError(f"run {candidate.run_id} does not match its sweep candidate")
    return child
