import json
import math
from pathlib import Path
from string import Formatter
from typing import Annotated, Any, Literal, Self

import regex
import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    HttpUrl,
    PositiveInt,
    RootModel,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)


class StrictModel(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
    )


class GenerationConfig(StrictModel):
    temperature: float = Field(ge=0.0)
    max_output_tokens: int = Field(ge=1)
    context_length: int = Field(ge=1)


class SyntheticWorkload(StrictModel):
    type: Literal["synthetic"] = "synthetic"
    target_input_tokens: PositiveInt
    case_count: PositiveInt = 1
    seed: int = 0


class ResourceConfig(StrictModel):
    enabled: bool = False
    sample_interval_seconds: float = Field(default=0.5, gt=0.0)
    gpu_provider: Literal["none", "auto", "nvidia", "amd"] = "none"


class NumericToleranceScorerConfig(StrictModel):
    type: Literal["numeric_tolerance"]
    absolute_tolerance: float = Field(ge=0.0)
    relative_tolerance: float = Field(ge=0.0)

    @field_validator("absolute_tolerance", "relative_tolerance")
    @classmethod
    def tolerances_are_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("numeric tolerances must be finite")
        return value


class RegexScorerConfig(StrictModel):
    type: Literal["regex"]
    mode: Literal["fullmatch", "search"] = "fullmatch"
    ignore_case: bool = False
    timeout_seconds: float = Field(default=0.1, gt=0.0)
    trim_response: bool = True

    @field_validator("timeout_seconds")
    @classmethod
    def timeout_is_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("regex matching timeout must be finite")
        return value


ScorerConfig = (
    Literal["classification"] | NumericToleranceScorerConfig | RegexScorerConfig
)


class OllamaBackendConfig(StrictModel):
    type: Literal["ollama"] = "ollama"


class OpenAICompatibleBackendConfig(StrictModel):
    type: Literal["openai_compatible"]
    base_url: HttpUrl
    api_key_env: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")

    @field_validator("base_url")
    @classmethod
    def base_url_has_no_query_or_fragment(cls, url: HttpUrl) -> HttpUrl:
        if url.query is not None or url.fragment is not None:
            raise ValueError("backend base URL must not contain a query or fragment")
        return url


BackendConfig = Annotated[
    OllamaBackendConfig | OpenAICompatibleBackendConfig,
    Field(discriminator="type"),
]


ArrivalDistribution = Literal["deterministic", "poisson", "gamma", "bursty"]


class BurstConfig(StrictModel):
    base_rate_per_second: FiniteFloat = Field(gt=0)
    burst_rate_per_second: FiniteFloat = Field(gt=0)
    base_duration_seconds: FiniteFloat = Field(gt=0)
    burst_duration_seconds: FiniteFloat = Field(gt=0)

    @model_validator(mode="after")
    def validate_periods(self) -> Self:
        if self.burst_rate_per_second <= self.base_rate_per_second:
            raise ValueError("burst rate must exceed base rate")
        if (
            not math.isfinite(self.cycle_seconds)
            or not 0 < self.cycle_intensity < math.inf
        ):
            raise ValueError("burst cycle duration or intensity is out of range")
        return self

    @field_validator("base_duration_seconds", "burst_duration_seconds")
    @classmethod
    def duration_at_scheduler_precision(cls, value: float) -> float:
        if not math.isfinite(value * 1e9) or value < 1e-9:
            raise ValueError("traffic periods must be representable in nanoseconds")
        return round(value * 1e9) / 1e9

    @property
    def cycle_ns(self) -> int:
        return round(self.base_duration_seconds * 1e9) + round(
            self.burst_duration_seconds * 1e9
        )

    @property
    def cycle_seconds(self) -> float:
        return self.base_duration_seconds + self.burst_duration_seconds

    @property
    def cycle_intensity(self) -> float:
        return (
            self.base_rate_per_second * self.base_duration_seconds
            + self.burst_rate_per_second * self.burst_duration_seconds
        )


class ExecutionConfig(StrictModel):
    warmup_runs: int = Field(ge=0)
    repetitions: int = Field(ge=1)
    mode: Literal["cold", "warm"] = "warm"
    client_concurrency: int = Field(default=1, ge=1)
    client_concurrency_levels: list[int] | None = Field(default=None, min_length=1)
    request_rate_per_second: FiniteFloat | None = Field(default=None, gt=0.0)
    arrival_distribution: ArrivalDistribution = "deterministic"
    arrival_seed: int = 0
    gamma_shape: FiniteFloat | None = Field(default=None, gt=0)
    burst: BurstConfig | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="before")
    @classmethod
    def concurrency_fields_are_exclusive(cls, data: object) -> object:
        if isinstance(data, dict) and {
            "client_concurrency",
            "client_concurrency_levels",
        }.issubset(data):
            raise ValueError(
                "define either client_concurrency or client_concurrency_levels, not both"
            )
        return data

    @field_validator("client_concurrency_levels")
    @classmethod
    def concurrency_levels_are_valid(cls, levels: list[int] | None) -> list[int] | None:
        if levels is None:
            return None
        if any(level < 1 for level in levels):
            raise ValueError("client concurrency levels must be positive")
        if len(levels) != len(set(levels)):
            raise ValueError("client concurrency levels must be unique")
        return levels

    @model_validator(mode="after")
    def warmups_match_execution_mode(self) -> "ExecutionConfig":
        if self.mode == "cold" and self.warmup_runs != 0:
            raise ValueError("cold mode does not allow warm-up runs")
        if self.mode == "warm" and self.warmup_runs == 0:
            raise ValueError("warm mode requires at least one warm-up run")
        if self.mode == "cold" and any(
            level > 1 for level in self.resolved_client_concurrency_levels
        ):
            raise ValueError("cold mode requires client concurrency of 1")
        if (self.arrival_distribution == "bursty") != (self.burst is not None):
            raise ValueError("burst settings are required only for bursty arrivals")
        if self.burst is not None and self.request_rate_per_second is not None:
            raise ValueError("bursty arrivals cannot specify request_rate_per_second")
        if self.mode == "cold" and self.resolved_request_rate_per_second is not None:
            raise ValueError("cold mode does not allow fixed request rates")
        if (
            self.client_concurrency_levels is not None
            and self.resolved_request_rate_per_second is not None
        ):
            raise ValueError(
                "fixed request rates cannot be combined with concurrency sweeps"
            )
        if self.resolved_request_rate_per_second is None and (
            self.arrival_distribution != "deterministic" or self.arrival_seed != 0
        ):
            raise ValueError("arrival settings require request_rate_per_second")
        if self.arrival_distribution == "gamma" and self.gamma_shape is None:
            raise ValueError("gamma arrivals require gamma_shape")
        if self.arrival_distribution != "gamma" and self.gamma_shape is not None:
            raise ValueError("gamma_shape is only valid for gamma arrivals")
        return self

    @property
    def resolved_request_rate_per_second(self) -> float | None:
        if self.burst is not None:
            return self.burst.cycle_intensity / self.burst.cycle_seconds
        return self.request_rate_per_second

    @property
    def resolved_client_concurrency_levels(self) -> list[int]:
        return self.client_concurrency_levels or [self.client_concurrency]

    @model_serializer(mode="wrap")
    def serialize_concurrency(self, handler: Any) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        # Keep the serialized defaults (and existing sweep candidate IDs) stable.
        if self.arrival_distribution == "deterministic" and self.arrival_seed == 0:
            data.pop("arrival_distribution", None)
            data.pop("arrival_seed", None)
        if self.gamma_shape is None:
            data.pop("gamma_shape", None)
        if self.request_rate_per_second is None:
            data.pop("request_rate_per_second", None)
        if self.client_concurrency_levels is None:
            data.pop("client_concurrency_levels", None)
        else:
            data.pop("client_concurrency", None)
        return data


PositiveMilliseconds = Annotated[FiniteFloat, Field(gt=0)]


class RequestObjectives(StrictModel):
    max_request_latency_ms: PositiveMilliseconds | None = None
    max_scheduled_to_completion_ms: PositiveMilliseconds | None = None
    max_ttft_ms: PositiveMilliseconds | None = None
    max_estimated_tpot_ms: PositiveMilliseconds | None = None
    require_correct: bool = False

    @model_validator(mode="after")
    def require_active_objective(self) -> Self:
        if not self.require_correct and all(
            value is None
            for value in (
                self.max_request_latency_ms,
                self.max_scheduled_to_completion_ms,
                self.max_ttft_ms,
                self.max_estimated_tpot_ms,
            )
        ):
            raise ValueError("configure at least one request requirement")
        return self


class AggregateObjectives(StrictModel):
    max_p95_request_latency_ms: PositiveMilliseconds | None = None
    max_p95_scheduled_to_completion_ms: PositiveMilliseconds | None = None
    max_p95_ttft_ms: PositiveMilliseconds | None = None
    max_p95_estimated_tpot_ms: PositiveMilliseconds | None = None
    max_failure_rate: FiniteFloat | None = Field(default=None, ge=0, le=1)
    min_pass_rate: FiniteFloat | None = Field(default=None, ge=0, le=1)
    min_goodput_rps: FiniteFloat | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def require_limit(self) -> Self:
        if not self.model_dump(exclude_none=True):
            raise ValueError("configure at least one aggregate objective")
        return self


class Objectives(StrictModel):
    request: RequestObjectives | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    aggregate: AggregateObjectives | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    @model_validator(mode="after")
    def validate_requirements(self) -> Self:
        if self.request is None:
            if self.aggregate is None:
                raise ValueError("configure request or aggregate objectives")
            if self.aggregate.min_goodput_rps is not None:
                raise ValueError("min_goodput_rps requires request objectives")
        return self


class BenchmarkSpec(StrictModel):
    objectives: Objectives | None = Field(default=None, exclude_if=lambda v: v is None)
    name: str = Field(min_length=1)
    models: list[str] = Field(min_length=2)
    prompt_template: str = Field(min_length=1)
    generation: GenerationConfig
    execution: ExecutionConfig
    dataset: str | None = Field(
        default=None, min_length=1, exclude_if=lambda v: v is None
    )
    workload: SyntheticWorkload | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    scorer: ScorerConfig
    response_mode: Literal["buffered", "streaming"] = "buffered"
    resources: ResourceConfig = Field(default_factory=ResourceConfig)
    backend: BackendConfig = Field(default_factory=OllamaBackendConfig)
    ollama_base_url: HttpUrl = HttpUrl("http://127.0.0.1:11434")
    request_timeout_seconds: float = Field(default=60.0, gt=0.0)

    @field_validator("models")
    @classmethod
    def model_names_are_valid(cls, models: list[str]) -> list[str]:
        if any(not model.strip() for model in models):
            raise ValueError("model names must not be empty")
        if len(models) != len(set(models)):
            raise ValueError("model names must be unique")
        return models

    @field_validator("prompt_template")
    @classmethod
    def prompt_has_one_input_field(cls, template: str) -> str:
        try:
            fields = [
                field_name
                for _, field_name, _, _ in Formatter().parse(template)
                if field_name is not None
            ]
        except ValueError as error:
            raise ValueError("prompt template is malformed") from error

        if fields != ["input"]:
            raise ValueError("prompt template must contain exactly one {input} field")

        try:
            template.format(input="validation input")
        except (IndexError, KeyError, ValueError) as error:
            raise ValueError("prompt template cannot format {input}") from error
        return template

    @field_validator("ollama_base_url")
    @classmethod
    def ollama_url_is_a_base_url(cls, url: HttpUrl) -> HttpUrl:
        if url.query is not None or url.fragment is not None:
            raise ValueError("Ollama base URL must not contain a query or fragment")
        return url

    @model_validator(mode="after")
    def validate_workload(self) -> Self:
        if (self.dataset is None) == (self.workload is None):
            raise ValueError("specify exactly one of dataset or workload")
        if self.workload is not None:
            if self.scorer != "classification":
                raise ValueError(
                    "synthetic final-word workloads require classification"
                )
            target = self.workload.target_input_tokens
            if (
                target + self.generation.max_output_tokens
                > self.generation.context_length
            ):
                raise ValueError(
                    "target_input_tokens plus max_output_tokens exceeds context_length"
                )
        return self

    @model_validator(mode="after")
    def backend_supports_execution_mode(self) -> "BenchmarkSpec":
        if self.backend.type == "openai_compatible" and self.execution.mode == "cold":
            raise ValueError("openai_compatible backend does not support cold mode")
        return self


class CandidateBenchmarkSpec(BenchmarkSpec):
    """A model axis selects one model; standalone benchmarks still require two."""

    models: list[str] = Field(min_length=1)


class _SweepValues[T](StrictModel):
    values: list[T] = Field(min_length=1)

    @field_validator("values")
    @classmethod
    def values_are_unique(cls, values: list[T]) -> list[T]:
        if len(values) != len(set(values)):
            raise ValueError("sweep values must be unique")
        return values


class ModelSweep(_SweepValues[str]):
    name: Literal["model"]

    @field_validator("values")
    @classmethod
    def model_names_are_valid(cls, values: list[str]) -> list[str]:
        return BenchmarkSpec.model_names_are_valid(values)


class IntegerSweep(_SweepValues[PositiveInt]):
    name: Literal[
        "context_length",
        "max_output_tokens",
        "generation.max_output_tokens",
        "client_concurrency",
        "target_input_tokens",
        "workload.target_input_tokens",
    ]


class TemperatureSweep(_SweepValues[Annotated[FiniteFloat, Field(ge=0)]]):
    name: Literal["temperature"]


class RequestRateSweep(_SweepValues[Annotated[FiniteFloat, Field(gt=0)]]):
    name: Literal["request_rate_per_second"]


SweepParameter = Annotated[
    ModelSweep | IntegerSweep | TemperatureSweep | RequestRateSweep,
    Field(discriminator="name"),
]


class SelectionConstraints(AggregateObjectives):
    min_successful_rps: FiniteFloat | None = Field(default=None, gt=0)
    max_peak_host_ram_mib: FiniteFloat | None = Field(default=None, gt=0)
    max_peak_device_vram_mib: FiniteFloat | None = Field(default=None, gt=0)


def constraint_metric(name: str) -> str:
    """Strip the min_ or max_ bound from a validated constraint name."""
    return name.partition("_")[2]


class ParetoObjective(StrictModel):
    metric: str
    direction: Literal["minimize", "maximize"]

    @field_validator("metric")
    @classmethod
    def known_metric(cls, value: str) -> str:
        if value not in {
            constraint_metric(name) for name in SelectionConstraints.model_fields
        }:
            raise ValueError(f"unsupported optimization metric: {value}")
        return value


class SweepSelection(StrictModel):
    constraints: SelectionConstraints
    objectives: list[ParetoObjective] | None = Field(
        default=None, min_length=1, exclude_if=lambda v: v is None
    )

    @field_validator("objectives")
    @classmethod
    def unique_objectives(
        cls, values: list[ParetoObjective] | None
    ) -> list[ParetoObjective] | None:
        if values and len({o.metric for o in values}) != len(values):
            raise ValueError("each optimization metric must appear only once")
        return values

    def validate_metrics(
        self, benchmark: BenchmarkSpec, *, sweeping_rate: bool = False
    ) -> None:
        metrics = {
            constraint_metric(name)
            for name in self.constraints.model_dump(exclude_none=True)
        }
        metrics.update(o.metric for o in self.objectives or [])
        if "goodput_rps" in metrics and (
            benchmark.objectives is None or benchmark.objectives.request is None
        ):
            raise ValueError("goodput_rps requires request objectives")
        if (
            metrics & {"p95_ttft_ms", "p95_estimated_tpot_ms"}
            and benchmark.response_mode != "streaming"
        ):
            raise ValueError("TTFT and estimated TPOT require streaming")
        if (
            "p95_scheduled_to_completion_ms" in metrics
            and not sweeping_rate
            and benchmark.execution.resolved_request_rate_per_second is None
        ):
            raise ValueError("scheduled latency requires scheduled traffic")
        if (
            metrics & {"peak_host_ram_mib", "peak_device_vram_mib"}
            and not benchmark.resources.enabled
        ):
            raise ValueError("memory metrics require enabled resource sampling")
        if (
            "peak_device_vram_mib" in metrics
            and benchmark.resources.gpu_provider == "none"
        ):
            raise ValueError("VRAM requires a GPU provider")


class SweepSpec(StrictModel):
    """Ordered overrides for a benchmark YAML, not an execution plan."""

    benchmark: str = Field(pattern=r"\S")
    parameters: list[SweepParameter] = Field(min_length=1)
    max_candidates: PositiveInt = 1_000
    selection: SweepSelection | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    @field_validator("parameters")
    @classmethod
    def parameter_names_are_unique(
        cls, parameters: list[SweepParameter]
    ) -> list[SweepParameter]:
        names = [parameter.name.split(".")[-1] for parameter in parameters]
        if len(names) != len(set(names)):
            raise ValueError("sweep parameter names must be unique")
        return parameters


class LoadedSweep(SweepSpec):
    """The referenced benchmark supplies every setting not explicitly swept."""

    base_benchmark: BenchmarkSpec = Field(exclude=True)

    @model_validator(mode="after")
    def execution_is_compatible(self) -> Self:
        if self.selection:
            self.selection.validate_metrics(
                self.base_benchmark,
                sweeping_rate=any(
                    p.name == "request_rate_per_second" for p in self.parameters
                ),
            )
        execution = self.base_benchmark.execution
        if execution.client_concurrency_levels is not None:
            raise ValueError("a sweep cannot nest client_concurrency_levels")
        # Each value replaces one scalar, never an execution-level sweep.
        base = execution.model_dump()
        for parameter in self.parameters:
            if (
                parameter.name
                in ("target_input_tokens", "workload.target_input_tokens")
                and self.base_benchmark.workload is None
            ):
                raise ValueError("target_input_tokens requires a synthetic workload")
            if parameter.name in ("client_concurrency", "request_rate_per_second"):
                for value in parameter.values:
                    try:
                        ExecutionConfig.model_validate({**base, parameter.name: value})
                    except ValidationError as error:
                        raise ValueError(
                            f"incompatible sweep value {parameter.name}={value}: {error}"
                        ) from error
        return self


class BenchmarkCase(StrictModel):
    id: str = Field(min_length=1)
    input: str = Field(min_length=1)
    expected: str | int | float

    @field_validator("expected")
    @classmethod
    def expected_is_valid(cls, value: Any) -> str | int | float:
        if isinstance(value, bool):
            # Pydantic validators use ValueError to produce a ValidationError.
            raise ValueError(  # noqa: TRY004
                "benchmark expected output cannot be boolean"
            )
        if isinstance(value, str):
            if not value:
                raise ValueError("benchmark expected output cannot be empty")
            return value
        if not math.isfinite(value):
            raise ValueError("benchmark expected output must be finite")
        return value


# we need a seprate class when we have a rule to enforce
# here the uniquesness of case_ids
class BenchmarkDataset(RootModel[list[BenchmarkCase]]):
    @model_validator(mode="after")
    def case_ids_are_unique(self) -> "BenchmarkDataset":
        case_ids = [case.id for case in self.root]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("benchmark case IDs must be unique")

        return self


def _read_yaml(path: Path) -> object:
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_run_config(path: Path) -> BenchmarkSpec | LoadedSweep:
    """Select one strict schema from the top-level fields, never the file name."""
    path = path.resolve()
    document = _read_yaml(path)
    if not isinstance(document, dict):
        raise TypeError("expected a benchmark or sweep YAML mapping")
    benchmark_fields = BenchmarkSpec.model_fields.keys() & document.keys()
    sweep_fields = SweepSpec.model_fields.keys() & document.keys()
    if benchmark_fields and sweep_fields:
        raise ValueError(
            f"ambiguous configuration: benchmark fields {sorted(benchmark_fields)} "
            f"cannot be mixed with sweep fields {sorted(sweep_fields)}"
        )
    if sweep_fields:
        return _resolve_sweep(path, document)
    if benchmark_fields:
        return _resolve_benchmark(path, document)
    raise ValueError(
        "unrecognized configuration: expected benchmark fields such as 'models' "
        "and 'dataset', or sweep fields 'benchmark' and 'parameters'"
    )


def load_benchmark(path: Path) -> BenchmarkSpec:
    path = path.resolve()
    return _resolve_benchmark(path, _read_yaml(path))


def _resolve_benchmark(benchmark_path: Path, document: object) -> BenchmarkSpec:
    benchmark = BenchmarkSpec.model_validate(document)
    if benchmark.dataset is None:
        return benchmark
    dataset_path = Path(benchmark.dataset)
    if not dataset_path.is_absolute():
        dataset_path = benchmark_path.parent / dataset_path

    return benchmark.model_copy(update={"dataset": str(dataset_path.resolve())})


def load_sweep(path: Path) -> LoadedSweep:
    """Resolve the base relative to the sweep, then its dataset relative to the base."""
    path = path.resolve()
    return _resolve_sweep(path, _read_yaml(path))


def _resolve_sweep(sweep_path: Path, document: object) -> LoadedSweep:
    sweep = SweepSpec.model_validate(document)
    benchmark_path = (sweep_path.parent / sweep.benchmark).resolve()
    return LoadedSweep(
        benchmark=str(benchmark_path),
        parameters=sweep.parameters,
        max_candidates=sweep.max_candidates,
        selection=sweep.selection,
        base_benchmark=load_benchmark(benchmark_path),
    )


def load_dataset(
    path: Path,
    scorer: ScorerConfig = "classification",
) -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []

    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            document: Any = json.loads(line)
            case = BenchmarkCase.model_validate(document)
            cases.append(case)

    dataset = BenchmarkDataset.model_validate(cases).root
    numeric_scoring = isinstance(scorer, NumericToleranceScorerConfig)
    regex_scoring = isinstance(scorer, RegexScorerConfig)
    for case in dataset:
        if numeric_scoring and not isinstance(case.expected, int | float):
            raise ValueError(
                f"numeric_tolerance requires a numeric expectation for case {case.id!r}"
            )
        if regex_scoring and not isinstance(case.expected, str):
            raise ValueError(
                f"regex requires a string expectation for case {case.id!r}"
            )
        if (
            not numeric_scoring
            and not regex_scoring
            and not isinstance(case.expected, str)
        ):
            raise ValueError(
                f"classification requires a string expectation for case {case.id!r}"
            )
        if regex_scoring:
            try:
                regex.compile(
                    case.expected,
                    regex.IGNORECASE if scorer.ignore_case else 0,
                )
            except regex.error as error:
                raise ValueError(
                    f"invalid regex expectation for case {case.id!r}: {error}"
                ) from error
    return dataset
