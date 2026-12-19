from string import Formatter
from typing import Literal

from pydantic import Field, field_validator, model_validator

from themis.config import (
    BenchmarkDataset,
    ExecutionConfig,
    GenerationConfig,
    NumericToleranceScorerConfig,
    RegexScorerConfig,
    ResourceConfig,
    ScorerConfig,
    StrictModel,
)
from themis.scoring import create_scorer

CapabilityRequirement = Literal[
    "required",
    "optional",
    "not_required",
    "unsupported",
    "unavailable",
]
RequirementAvailability = Literal["required", "unsupported", "unavailable"]


class BackendCapabilityRequirements(StrictModel):
    streaming: CapabilityRequirement
    warm_up: CapabilityRequirement
    model_unload: CapabilityRequirement
    backend_timings: CapabilityRequirement


class BackendRequirement(StrictModel):
    availability: RequirementAvailability
    type: Literal["ollama", "openai_compatible"] | None
    capabilities: BackendCapabilityRequirements

    @model_validator(mode="after")
    def type_matches_availability(self) -> "BackendRequirement":
        if self.availability == "required" and self.type is None:
            raise ValueError("a required backend must declare its type")
        if self.availability != "required" and self.type is not None:
            raise ValueError(
                "an unavailable or unsupported backend cannot declare a type"
            )
        if self.availability == "unavailable" and any(
            requirement != "unavailable"
            for requirement in self.capabilities.model_dump().values()
        ):
            raise ValueError(
                "an unavailable backend must mark every capability unavailable"
            )
        if self.availability == "unsupported" and any(
            requirement != "unsupported"
            for requirement in self.capabilities.model_dump().values()
        ):
            raise ValueError(
                "an unsupported backend must mark every capability unsupported"
            )
        return self


class ScorerRequirement(StrictModel):
    availability: RequirementAvailability
    configuration: ScorerConfig | None

    @model_validator(mode="after")
    def configuration_matches_availability(self) -> "ScorerRequirement":
        if self.availability == "required" and self.configuration is None:
            raise ValueError("a required scorer must include its configuration")
        if self.availability != "required" and self.configuration is not None:
            raise ValueError(
                "an unavailable or unsupported scorer cannot include configuration"
            )
        return self


class BenchmarkBundle(StrictModel):
    schema_version: Literal["1.0"]
    bundle_id: str = Field(
        min_length=1,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
    )
    name: str = Field(min_length=1)
    models: list[str] = Field(min_length=2)
    prompt_template: str = Field(min_length=1)
    generation: GenerationConfig
    execution: ExecutionConfig
    response_mode: Literal["buffered", "streaming"]
    resources: ResourceConfig
    backend_requirement: BackendRequirement
    scorer_requirement: ScorerRequirement
    dataset: BenchmarkDataset
    dataset_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("name")
    @classmethod
    def name_is_not_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("benchmark name must not be whitespace")
        return value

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

    @model_validator(mode="after")
    def dataset_matches_scorer(self) -> "BenchmarkBundle":
        if not self.dataset.root:
            raise ValueError("benchmark bundle dataset must not be empty")
        scorer = self.scorer_requirement.configuration
        if scorer is None:
            return self
        for case in self.dataset.root:
            if isinstance(scorer, NumericToleranceScorerConfig) and not isinstance(
                case.expected, int | float
            ):
                raise ValueError(  # noqa: TRY004 - Pydantic validation error
                    "numeric_tolerance requires numeric dataset expectations"
                )
            if isinstance(scorer, RegexScorerConfig) and not isinstance(
                case.expected, str
            ):
                raise ValueError(  # noqa: TRY004 - Pydantic validation error
                    "regex requires string dataset expectations"
                )
            if scorer == "classification" and not isinstance(case.expected, str):
                raise ValueError("classification requires string dataset expectations")
        create_scorer(
            scorer,
            expected_values=[case.expected for case in self.dataset.root],
        )
        return self
