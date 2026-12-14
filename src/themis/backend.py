from collections.abc import Iterator
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import Field, model_validator

from themis.config import StrictModel


class BackendIdentity(StrictModel):
    name: str = Field(min_length=1)
    version: str | None = None


class BackendCapabilities(StrictModel):
    buffered_generation: bool
    streaming_generation: bool
    warm_up: bool
    unload: bool
    cold_requests: bool
    resident_requests: bool


class GenerationRequest(StrictModel):
    model_name: str = Field(min_length=1)
    prompt: str
    streaming: bool
    model_retention: Literal["unload_after", "resident"]
    temperature: float = Field(ge=0.0)
    max_output_tokens: int = Field(ge=1)
    context_length: int = Field(ge=1)


class GenerationResponse(StrictModel):
    text: str
    backend_duration_ns: int | None = Field(default=None, gt=0)
    load_duration_ns: int | None = Field(default=None, ge=0)
    prompt_token_count: int | None = Field(default=None, ge=0)
    prompt_duration_ns: int | None = Field(default=None, ge=0)
    output_token_count: int | None = Field(default=None, ge=0)
    output_duration_ns: int | None = Field(default=None, ge=0)
    raw_response: dict[str, Any]


class GenerationStreamChunk(StrictModel):
    text: str = ""
    done: bool = False
    final_response: GenerationResponse | None = None
    raw_chunk: dict[str, Any]

    @model_validator(mode="after")
    def final_response_matches_done(self) -> "GenerationStreamChunk":
        if self.done != (self.final_response is not None):
            raise ValueError("only a final stream chunk may contain the final response")
        return self


@runtime_checkable
class InferenceBackend(Protocol):
    @property
    def identity(self) -> BackendIdentity: ...

    @property
    def capabilities(self) -> BackendCapabilities: ...

    def health_check(self) -> BackendIdentity: ...

    def generate(self, request: GenerationRequest) -> GenerationResponse: ...

    def generate_stream(
        self, request: GenerationRequest
    ) -> Iterator[GenerationStreamChunk]: ...

    def warm_up(self, request: GenerationRequest) -> None: ...

    def unload(self, model_name: str) -> None: ...
