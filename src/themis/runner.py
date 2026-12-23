import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from math import sqrt
from pathlib import Path
from statistics import mean, median, variance
from threading import Lock
from typing import Any, Literal, Protocol

from pydantic import Field, field_validator, model_validator

from themis.arrivals import (
    TrafficPeriod,
    plan_arrivals,
    realized_scheduled_rate,
    traffic_period,
    validate_schedule,
)
from themis.backend import (
    GenerationRequest,
    GenerationResponse,
    InferenceBackend,
)
from themis.config import (
    BenchmarkCase,
    BenchmarkSpec,
    CandidateBenchmarkSpec,
    StrictModel,
    load_benchmark,
)
from themis.resources import (
    GPU_COMMAND_TIMEOUT_SECONDS,
    CommandRunner,
    GpuCollector,
    ResourcePhaseSummary,
    ResourceRecorder,
    ResourceSample,
    ResourceSampler,
    ToolFinder,
    aggregate_resources,
    resolve_gpu_collector,
    run_gpu_command,
)
from themis.scoring import Scorer, ScorerIdentity, create_scorer
from themis.workload import load_cases


def _estimate_tpot_ns(
    duration_ns: int | None, tokens: int | None, chunk_count: int
) -> float | None:
    # One chunk may contain several tokens. Never substitute chunk count for usage.
    if not duration_ns or tokens is None or tokens < 2 or tokens < chunk_count:
        return None
    return duration_ns / (tokens - 1)


class StreamTiming(StrictModel):
    """Completed stream only. Offsets are relative to the client request start."""

    chunk_arrival_offsets_ns: list[int]
    chunk_count: int = Field(ge=0)
    streaming_duration_ns: int | None = Field(ge=0)
    estimated_tpot_ns: float | None = Field(gt=0)

    @model_validator(mode="after")
    def validate_offsets(self) -> "StreamTiming":
        offsets = self.chunk_arrival_offsets_ns
        if len(offsets) != self.chunk_count:
            raise ValueError("stream chunk count does not match arrival offsets")
        if offsets and (offsets[0] < 0 or any(a > b for a, b in pairwise(offsets))):
            raise ValueError("stream offsets must be nonnegative and nondecreasing")
        duration = offsets[-1] - offsets[0] if len(offsets) >= 2 else None
        if self.streaming_duration_ns != duration:
            raise ValueError("stream duration does not match arrival offsets")
        return self

    @property
    def inter_chunk_latencies_ns(self) -> list[int]:
        return [b - a for a, b in pairwise(self.chunk_arrival_offsets_ns)]


# measures individual case for a model
class ModelMeasurement(StrictModel):
    traffic_period: TrafficPeriod | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    model_name: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    repetition: int = Field(ge=1)
    sequence_index: int = Field(default=1, ge=1)
    execution_segment_id: str = Field(default="initial", min_length=1)
    client_concurrency: int | None = Field(default=None, ge=1)
    request_rate_per_second: float | None = Field(default=None, gt=0.0)
    scheduled_offset_ns: int | None = Field(default=None, ge=0)
    scheduling_delay_ns: int | None = Field(default=None, ge=0)
    response_text: str
    is_correct: bool
    score: float | None = None
    scorer_identity: ScorerIdentity = Field(
        default_factory=lambda: ScorerIdentity(name="exact_match", version="1")
    )
    score_details: dict[str, Any] | None = None

    client_duration_ns: int = Field(gt=0)
    ttft_ns: int | None = Field(default=None, gt=0)
    stream_timing: StreamTiming | None = None
    ollama_duration_ns: int | None = Field(default=None, gt=0)
    load_duration_ns: int | None = Field(default=None, ge=0)

    prompt_token_count: int | None = Field(default=None, ge=0)
    prompt_duration_ns: int | None = Field(default=None, ge=0)
    output_token_count: int | None = Field(default=None, ge=0)
    output_duration_ns: int | None = Field(default=None, ge=0)

    raw_response: dict[str, Any]

    @property
    def scheduled_to_completion_ns(self) -> int | None:
        # Delay ends at submission. Worker handoff time is not recorded.
        if self.scheduling_delay_ns is None:
            return None
        return self.scheduling_delay_ns + self.client_duration_ns

    @model_validator(mode="after")
    def scheduling_fields_are_consistent(self) -> "ModelMeasurement":
        scheduling_values = (self.scheduled_offset_ns, self.scheduling_delay_ns)
        if self.request_rate_per_second is None and any(
            value is not None for value in scheduling_values
        ):
            raise ValueError("scheduled timing requires a request rate")
        if self.request_rate_per_second is not None and any(
            value is None for value in scheduling_values
        ):
            raise ValueError("rate-limited measurements require scheduled timing")
        return self

    @model_validator(mode="after")
    def validate_stream_timing(self) -> "ModelMeasurement":
        timing = self.stream_timing
        if timing is None:
            return self
        offsets = timing.chunk_arrival_offsets_ns
        if offsets and (
            self.ttft_ns != max(1, offsets[0]) or offsets[-1] > self.client_duration_ns
        ):
            raise ValueError("stream offsets conflict with TTFT or client duration")
        if (
            timing.estimated_tpot_ns is not None
            and timing.estimated_tpot_ns
            != _estimate_tpot_ns(
                timing.streaming_duration_ns,
                self.output_token_count,
                timing.chunk_count,
            )
        ):
            raise ValueError(
                "estimated TPOT conflicts with stream duration or token count"
            )
        return self

    @property
    def prompt_tokens_per_second(self) -> float | None:
        if self.prompt_duration_ns in (None, 0) or self.prompt_token_count is None:
            return None
        return self.prompt_token_count / (self.prompt_duration_ns / 1_000_000_000)

    @property
    def output_tokens_per_second(self) -> float | None:
        if self.output_duration_ns in (None, 0) or self.output_token_count is None:
            return None
        return self.output_token_count / (self.output_duration_ns / 1_000_000_000)


class ErrorInformation(StrictModel):
    error_type: str = Field(min_length=1)
    message: str


class TrialRecord(StrictModel):
    traffic_period: TrafficPeriod | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    schema_version: Literal["1.0"]
    model_name: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    repetition: int = Field(ge=1)
    sequence_index: int = Field(default=1, ge=1)
    execution_segment_id: str = Field(default="initial", min_length=1)
    client_concurrency: int | None = Field(default=None, ge=1)
    request_rate_per_second: float | None = Field(default=None, gt=0.0)
    scheduled_offset_ns: int | None = Field(default=None, ge=0)
    scheduling_delay_ns: int | None = Field(default=None, ge=0)
    execution_mode: Literal["cold", "warm"]
    started_at: datetime
    finished_at: datetime
    status: Literal["succeeded", "failed"]
    measurement: ModelMeasurement | None = None
    error: ErrorInformation | None = None

    @field_validator("started_at", "finished_at")
    @classmethod
    def timestamps_are_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ValueError("trial timestamps must be timezone-aware UTC")
        return value

    @model_validator(mode="after")
    def outcome_is_consistent(self) -> "TrialRecord":
        scheduling_values = (self.scheduled_offset_ns, self.scheduling_delay_ns)
        if self.request_rate_per_second is None and any(
            value is not None for value in scheduling_values
        ):
            raise ValueError("scheduled timing requires a request rate")
        if self.request_rate_per_second is not None and any(
            value is None for value in scheduling_values
        ):
            raise ValueError("rate-limited trials require scheduled timing")
        if self.finished_at < self.started_at:
            raise ValueError("trial finish timestamp cannot precede start timestamp")
        if self.status == "succeeded":
            if self.measurement is None or self.error is not None:
                raise ValueError("successful trial requires a measurement and no error")
            if (
                self.measurement.model_name != self.model_name
                or self.measurement.case_id != self.case_id
                or self.measurement.repetition != self.repetition
                or self.measurement.sequence_index != self.sequence_index
                or self.measurement.execution_segment_id != self.execution_segment_id
                or self.measurement.client_concurrency != self.client_concurrency
                or self.measurement.request_rate_per_second
                != self.request_rate_per_second
                or self.measurement.scheduled_offset_ns != self.scheduled_offset_ns
                or self.measurement.scheduling_delay_ns != self.scheduling_delay_ns
                or self.measurement.traffic_period != self.traffic_period
            ):
                raise ValueError("trial identity must match its measurement")
        elif self.error is None or self.measurement is not None:
            raise ValueError("failed trial requires an error and no measurement")
        return self


TrialRecorder = Callable[[TrialRecord], None]


# correctness
class ModelQualitySummary(StrictModel):
    model_name: str = Field(min_length=1)
    client_concurrency: int = Field(default=1, ge=1)
    evaluated_run_count: int = Field(ge=0)
    correct_run_count: int = Field(ge=0)
    accuracy: float = Field(ge=0.0, le=1.0)
    scorer_identity: ScorerIdentity = Field(
        default_factory=lambda: ScorerIdentity(name="exact_match", version="1")
    )
    mean_absolute_error: float | None = Field(default=None, ge=0.0)
    median_absolute_error: float | None = Field(default=None, ge=0.0)
    timeout_count: int = Field(default=0, ge=0)


class ObservationCounts(StrictModel):
    valid_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)


class MetricStatistics(StrictModel):
    mean: float
    median: float
    sample_count: int | None = Field(default=None, ge=1)
    minimum: float | None = None
    maximum: float | None = None
    p50: float | None = None
    p95: float | None = None
    sample_variance: float | None = Field(default=None, ge=0)
    sample_standard_deviation: float | None = Field(default=None, ge=0)
    coefficient_of_variation: float | None = Field(default=None, ge=0)
    q1: float | None = None
    q3: float | None = None
    interquartile_range: float | None = Field(default=None, ge=0)


class DistributionStatistics(MetricStatistics):
    sample_count: int = Field(ge=1)
    minimum: float
    maximum: float
    p50: float
    p95: float


class LatencyMetric(StrictModel):
    sample_count: int = Field(ge=1)
    median: float = Field(ge=0)
    p95: float = Field(ge=0)


class TimingInconsistency(StrictModel):
    sequence_index: int = Field(ge=1)
    relationship: Literal[
        "components_exceed_backend", "backend_exceeds_request", "ttft_exceeds_request"
    ]
    difference_ns: int = Field(lt=0)


class LatencyBreakdown(StrictModel):
    scheduling_delay_ns: LatencyMetric | None
    request_latency_ns: LatencyMetric | None
    scheduled_to_completion_ns: LatencyMetric | None
    backend_total_ns: LatencyMetric | None
    backend_load_ns: LatencyMetric | None
    backend_prefill_ns: LatencyMetric | None
    backend_decoding_ns: LatencyMetric | None
    backend_unattributed_ns: LatencyMetric | None
    client_minus_backend_ns: LatencyMetric | None
    inconsistencies: list[TimingInconsistency]


class StreamingStatistics(StrictModel):
    chunk_count: DistributionStatistics
    streaming_duration_ns: DistributionStatistics | None
    inter_chunk_latency_ns: DistributionStatistics | None
    estimated_tpot_ns: DistributionStatistics | None


class PeriodStatistics(StrictModel):
    total_trial_count: int = Field(gt=0)
    failed_trial_count: int = Field(ge=0)
    failure_rate: float = Field(ge=0, le=1)
    client_duration_ns: DistributionStatistics | None
    ttft_ns: DistributionStatistics | None
    scheduling_delay_ns: DistributionStatistics | None


class TrafficStatistics(StrictModel):
    base: PeriodStatistics | None
    burst: PeriodStatistics | None


# efficiency
class ModelPerformanceSummary(StrictModel):
    latency_breakdown: LatencyBreakdown | None = None
    streaming: StreamingStatistics | None = None
    traffic_periods: TrafficStatistics | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    observation_counts: dict[str, ObservationCounts] = Field(default_factory=dict)
    model_name: str = Field(min_length=1)
    client_concurrency: int = Field(default=1, ge=1)
    measured_run_count: int = Field(ge=0)
    client_duration_ns: MetricStatistics
    ttft_ns: MetricStatistics | None = None
    ollama_duration_ns: MetricStatistics | None
    load_duration_ns: MetricStatistics | None
    prompt_duration_ns: MetricStatistics | None = None
    output_duration_ns: MetricStatistics | None = None
    prompt_tokens_per_second: MetricStatistics | None
    output_tokens_per_second: MetricStatistics | None
    measured_wall_duration_ns: int | None = Field(default=None, gt=0)
    completed_trials_per_second: float | None = Field(default=None, ge=0.0)
    failed_run_count: int = Field(default=0, ge=0)
    failure_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    offered_requests_per_second: float | None = Field(default=None, gt=0.0)
    realized_scheduled_requests_per_second: float | None = Field(default=None, gt=0.0)
    achieved_requests_per_second: float | None = Field(default=None, ge=0.0)
    scheduling_delay_ns: MetricStatistics | None = None
    peak_in_flight_requests: int | None = Field(default=None, ge=1)


# measures complete execution (all models, all cases, all repetitions)
class BenchmarkResult(StrictModel):
    schema_version: Literal["1.0"]
    started_at: datetime
    ended_at: datetime
    benchmark_spec: BenchmarkSpec | CandidateBenchmarkSpec
    cases: list[BenchmarkCase]
    measurements: list[ModelMeasurement]
    quality_summaries: list[ModelQualitySummary]
    performance_summaries: list[ModelPerformanceSummary]
    resource_summaries: list[ResourcePhaseSummary] = Field(default_factory=list)

    @field_validator("started_at", "ended_at")
    @classmethod
    def timestamps_are_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ValueError("benchmark timestamps must be timezone-aware UTC")
        return value

    @model_validator(mode="after")
    def timestamps_are_ordered(self) -> "BenchmarkResult":
        if self.ended_at < self.started_at:
            raise ValueError("benchmark end timestamp cannot precede start timestamp")
        return self


class PhaseResourceSampler(Protocol):
    def start(self) -> None: ...

    def stop(self) -> None: ...


ResourceSamplerFactory = Callable[
    [str, int, float | None, ResourceRecorder], PhaseResourceSampler
]


def _generation_request(
    benchmark: BenchmarkSpec,
    case: BenchmarkCase,
    model_name: str,
) -> GenerationRequest:
    return GenerationRequest(
        model_name=model_name,
        prompt=benchmark.prompt_template.format(input=case.input),
        streaming=benchmark.response_mode == "streaming",
        model_retention=(
            "unload_after" if benchmark.execution.mode == "cold" else "resident"
        ),
        temperature=benchmark.generation.temperature,
        max_output_tokens=benchmark.generation.max_output_tokens,
        context_length=benchmark.generation.context_length,
    )


def _warm_up_model(
    backend: InferenceBackend,
    benchmark: BenchmarkSpec,
    case: BenchmarkCase,
    model_name: str,
) -> None:
    backend.warm_up(_generation_request(benchmark, case, model_name))


def _request_model(
    backend: InferenceBackend,
    benchmark: BenchmarkSpec,
    case: BenchmarkCase,
    model_name: str,
    clock_ns: Callable[[], int],
) -> tuple[GenerationResponse, int, int | None, StreamTiming | None]:
    request = _generation_request(benchmark, case, model_name)
    if request.streaming:
        return _request_streaming_model(backend, request, clock_ns)

    started_ns = clock_ns()
    response = backend.generate(request)
    client_duration_ns = max(1, clock_ns() - started_ns)
    return response, client_duration_ns, None, None


def _request_streaming_model(
    backend: InferenceBackend,
    request: GenerationRequest,
    clock_ns: Callable[[], int],
) -> tuple[GenerationResponse, int, int | None, StreamTiming]:
    offsets: list[int] = []
    content: list[str] = []
    ttft_ns: int | None = None
    final_response: GenerationResponse | None = None
    started_ns = clock_ns()
    for chunk in backend.generate_stream(request):
        if chunk.done:
            # A terminal event may carry text. Retain legacy TTFT but never
            # treat termination as another timed content chunk.
            if chunk.text and ttft_ns is None:
                ttft_ns = max(1, clock_ns() - started_ns)
            final_response = chunk.final_response
        elif chunk.text:
            offsets.append(clock_ns() - started_ns)
            content.append(chunk.text)
            if ttft_ns is None:
                ttft_ns = max(1, offsets[0])
    client_duration_ns = max(1, clock_ns() - started_ns)
    if final_response is None:
        raise ValueError("stream ended without a final response")
    duration = offsets[-1] - offsets[0] if len(offsets) >= 2 else None
    # Usage covers the whole response, including any untimed terminal text.
    tpot = _estimate_tpot_ns(duration, final_response.output_token_count, len(offsets))
    if tpot is not None and "".join(content) != final_response.text:
        tpot = None
    timing = StreamTiming(
        chunk_arrival_offsets_ns=offsets,
        chunk_count=len(offsets),
        streaming_duration_ns=duration,
        estimated_tpot_ns=tpot,
    )
    return final_response, client_duration_ns, ttft_ns, timing


def validate_backend_capabilities(
    backend: InferenceBackend,
    benchmark: BenchmarkSpec,
) -> None:
    capabilities = backend.capabilities
    if benchmark.response_mode == "streaming" and not capabilities.streaming_generation:
        raise ValueError("configured backend does not support streaming generation")
    if benchmark.response_mode == "buffered" and not capabilities.buffered_generation:
        raise ValueError("configured backend does not support buffered generation")
    if benchmark.execution.mode == "cold" and (
        not capabilities.cold_requests or not capabilities.unload
    ):
        raise ValueError(
            "configured backend does not support cold lifecycle requests and unloading"
        )
    if benchmark.execution.mode == "warm" and (
        not capabilities.warm_up or not capabilities.resident_requests
    ):
        raise ValueError("configured backend does not support warm lifecycle requests")


def run_model(
    backend: InferenceBackend,
    benchmark: BenchmarkSpec,
    case: BenchmarkCase,
    model_name: str,
    repetition: int,
    record_trial: TrialRecorder | None = None,
    sequence_index: int = 1,
    client_concurrency: int = 1,
    request_rate_per_second: float | None = None,
    scheduled_offset_ns: int | None = None,
    scheduling_delay_ns: int | None = None,
    scorer: Scorer | None = None,
    execution_segment_id: str = "initial",
    period: TrafficPeriod | None = None,
    clock_ns: Callable[[], int] | None = None,
) -> ModelMeasurement:
    validate_backend_capabilities(backend, benchmark)
    selected_scorer = scorer or create_scorer(
        benchmark.scorer,
        expected_values=[case.expected],
    )
    started_at = datetime.now(UTC)
    try:
        response, client_duration_ns, ttft_ns, stream_timing = _request_model(
            backend, benchmark, case, model_name, clock_ns or time.perf_counter_ns
        )
        response_text = response.text
        score_result = selected_scorer.score(response_text, case.expected)
        measurement = ModelMeasurement(
            traffic_period=period,
            model_name=model_name,
            case_id=case.id,
            repetition=repetition,
            sequence_index=sequence_index,
            execution_segment_id=execution_segment_id,
            client_concurrency=client_concurrency,
            request_rate_per_second=request_rate_per_second,
            scheduled_offset_ns=scheduled_offset_ns,
            scheduling_delay_ns=scheduling_delay_ns,
            response_text=response_text,
            is_correct=score_result.passed,
            score=score_result.score,
            scorer_identity=selected_scorer.identity,
            score_details=score_result.details,
            client_duration_ns=client_duration_ns,
            ttft_ns=ttft_ns,
            stream_timing=stream_timing,
            ollama_duration_ns=response.backend_duration_ns,
            load_duration_ns=response.load_duration_ns,
            prompt_token_count=response.prompt_token_count,
            prompt_duration_ns=response.prompt_duration_ns,
            output_token_count=response.output_token_count,
            output_duration_ns=response.output_duration_ns,
            raw_response=response.raw_response,
        )
    except Exception as error:
        if record_trial is not None:
            failed_record = TrialRecord(
                traffic_period=period,
                schema_version="1.0",
                model_name=model_name,
                case_id=case.id,
                repetition=repetition,
                sequence_index=sequence_index,
                execution_segment_id=execution_segment_id,
                client_concurrency=client_concurrency,
                request_rate_per_second=request_rate_per_second,
                scheduled_offset_ns=scheduled_offset_ns,
                scheduling_delay_ns=scheduling_delay_ns,
                execution_mode=benchmark.execution.mode,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                status="failed",
                error=ErrorInformation(
                    error_type=type(error).__name__,
                    message=str(error),
                ),
            )
            # A persistence failure cannot make the measured failure disappear.
            with suppress(Exception):
                record_trial(failed_record)
        raise

    if record_trial is not None:
        record_trial(
            TrialRecord(
                traffic_period=period,
                schema_version="1.0",
                model_name=model_name,
                case_id=case.id,
                repetition=repetition,
                sequence_index=sequence_index,
                execution_segment_id=execution_segment_id,
                client_concurrency=client_concurrency,
                request_rate_per_second=request_rate_per_second,
                scheduled_offset_ns=scheduled_offset_ns,
                scheduling_delay_ns=scheduling_delay_ns,
                execution_mode=benchmark.execution.mode,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                status="succeeded",
                measurement=measurement,
            )
        )
    return measurement


class _SynchronizedTrialRecorder:
    def __init__(self, recorder: TrialRecorder) -> None:
        self._recorder = recorder
        self._lock = Lock()

    def __call__(self, record: TrialRecord) -> None:
        with self._lock:
            self._recorder(record)


def _measure_model_cases(
    backend: InferenceBackend,
    benchmark: BenchmarkSpec,
    cases: list[BenchmarkCase],
    model_name: str,
    record_trial: TrialRecorder | None,
    sequence_start: int,
    client_concurrency: int,
    measured_started_ns: int,
    monotonic_ns: Callable[[], int],
    sleep: Callable[[float], None],
    scorer: Scorer,
    included_sequence_indices: set[int] | None,
    execution_segment_id: str,
    arrival_offsets_ns: list[int] | None = None,
) -> tuple[list[ModelMeasurement], int | None]:
    jobs: list[tuple[int, BenchmarkCase, int]] = []
    sequence_index = sequence_start
    for case in cases:
        for repetition in range(1, benchmark.execution.repetitions + 1):
            jobs.append((sequence_index, case, repetition))
            sequence_index += 1
    if included_sequence_indices is not None:
        jobs = [job for job in jobs if job[0] in included_sequence_indices]

    if arrival_offsets_ns is not None:
        return _measure_rate_limited_jobs(
            backend,
            benchmark,
            model_name,
            record_trial,
            jobs,
            client_concurrency,
            measured_started_ns,
            monotonic_ns,
            sleep,
            scorer,
            execution_segment_id,
            [arrival_offsets_ns[sequence - sequence_start] for sequence, _, _ in jobs],
        )

    if client_concurrency == 1:
        measurements: list[ModelMeasurement] = []
        for job_sequence, case, repetition in jobs:
            measurements.append(
                run_model(
                    backend,
                    benchmark,
                    case,
                    model_name,
                    repetition,
                    record_trial,
                    job_sequence,
                    client_concurrency,
                    scorer=scorer,
                    execution_segment_id=execution_segment_id,
                )
            )
        return measurements, None

    synchronized_recorder = (
        _SynchronizedTrialRecorder(record_trial) if record_trial is not None else None
    )
    with ThreadPoolExecutor(
        max_workers=client_concurrency,
        thread_name_prefix="themis-trial",
    ) as executor:
        futures = [
            executor.submit(
                run_model,
                backend,
                benchmark,
                case,
                model_name,
                repetition,
                synchronized_recorder,
                job_sequence,
                client_concurrency,
                scorer=scorer,
                execution_segment_id=execution_segment_id,
            )
            for job_sequence, case, repetition in jobs
        ]
        return [future.result() for future in futures], None


def _measure_rate_limited_jobs(
    backend: InferenceBackend,
    benchmark: BenchmarkSpec,
    model_name: str,
    record_trial: TrialRecorder | None,
    jobs: list[tuple[int, BenchmarkCase, int]],
    client_concurrency: int,
    measured_started_ns: int,
    monotonic_ns: Callable[[], int],
    sleep: Callable[[float], None],
    scorer: Scorer,
    execution_segment_id: str,
    offsets_ns: list[int],
) -> tuple[list[ModelMeasurement], int]:
    request_rate = benchmark.execution.resolved_request_rate_per_second
    if request_rate is None:
        raise ValueError("request rate is required for rate-limited execution")

    synchronized_recorder = (
        _SynchronizedTrialRecorder(record_trial) if record_trial is not None else None
    )
    # A resumed phase starts now, retaining even gaps across non-contiguous jobs.
    origin = offsets_ns[0]
    futures: list[Future[ModelMeasurement]] = []
    pending: set[Future[ModelMeasurement]] = set()
    peak_in_flight = 0
    with ThreadPoolExecutor(
        max_workers=client_concurrency,
        thread_name_prefix="themis-rate-trial",
    ) as executor:
        for job_index, (job_sequence, case, repetition) in enumerate(jobs):
            pending = {future for future in pending if not future.done()}
            while len(pending) >= client_concurrency:
                _, pending = wait(pending, return_when=FIRST_COMPLETED)

            scheduled_offset_ns = offsets_ns[job_index] - origin
            scheduled_at_ns = measured_started_ns + scheduled_offset_ns
            now_ns = monotonic_ns()
            if now_ns < scheduled_at_ns:
                sleep((scheduled_at_ns - now_ns) / 1_000_000_000)
            scheduling_delay_ns = max(0, monotonic_ns() - scheduled_at_ns)

            future = executor.submit(
                run_model,
                backend,
                benchmark,
                case,
                model_name,
                repetition,
                synchronized_recorder,
                job_sequence,
                client_concurrency,
                request_rate,
                scheduled_offset_ns,
                scheduling_delay_ns,
                scorer,
                execution_segment_id,
                period=traffic_period(benchmark.execution.burst, offsets_ns[job_index])
                if benchmark.execution.burst is not None
                else None,
            )
            futures.append(future)
            pending.add(future)
            peak_in_flight = max(peak_in_flight, len(pending))

        return [future.result() for future in futures], peak_in_flight


def _execute_warm_model(
    backend: InferenceBackend,
    benchmark: BenchmarkSpec,
    cases: list[BenchmarkCase],
    model_name: str,
    record_trial: TrialRecorder | None,
    sequence_start: int,
    client_concurrency: int,
    monotonic_ns: Callable[[], int],
    sleep: Callable[[float], None],
    resource_sampler_factory: ResourceSamplerFactory | None,
    record_resource: ResourceRecorder,
    scorer: Scorer,
    included_sequence_indices: set[int] | None,
    execution_segment_id: str,
    arrival_offsets_ns: list[int] | None,
) -> tuple[list[ModelMeasurement], int, int | None]:
    if backend.capabilities.unload:
        backend.unload(model_name)
    try:
        for _ in range(benchmark.execution.warmup_runs):
            _warm_up_model(backend, benchmark, cases[0], model_name)
        sampler = _start_resource_sampler(
            resource_sampler_factory,
            model_name,
            client_concurrency,
            benchmark.execution.resolved_request_rate_per_second,
            record_resource,
        )
        measured_started_ns = monotonic_ns()
        try:
            measurements, peak_in_flight = _measure_model_cases(
                backend,
                benchmark,
                cases,
                model_name,
                record_trial,
                sequence_start,
                client_concurrency,
                measured_started_ns,
                monotonic_ns,
                sleep,
                scorer,
                included_sequence_indices,
                execution_segment_id,
                arrival_offsets_ns,
            )
            measured_wall_duration_ns = max(1, monotonic_ns() - measured_started_ns)
        except BaseException:
            _stop_resource_sampler(sampler, suppress_errors=True)
            raise
        _stop_resource_sampler(sampler)
    except BaseException:
        # Cleanup is best-effort when benchmark work has already failed; the
        # original error is the actionable cause and must remain visible.
        with suppress(Exception):
            if backend.capabilities.unload:
                backend.unload(model_name)
        raise

    if backend.capabilities.unload:
        backend.unload(model_name)
    return measurements, measured_wall_duration_ns, peak_in_flight


def _start_resource_sampler(
    factory: ResourceSamplerFactory | None,
    model_name: str,
    client_concurrency: int,
    request_rate_per_second: float | None,
    recorder: ResourceRecorder,
) -> PhaseResourceSampler | None:
    if factory is None:
        return None
    sampler = factory(
        model_name,
        client_concurrency,
        request_rate_per_second,
        recorder,
    )
    sampler.start()
    return sampler


def _stop_resource_sampler(
    sampler: PhaseResourceSampler | None,
    *,
    suppress_errors: bool = False,
) -> None:
    if sampler is None:
        return
    if suppress_errors:
        with suppress(BaseException):
            sampler.stop()
        return
    sampler.stop()


def execute_benchmark(
    backend: InferenceBackend,
    benchmark: BenchmarkSpec,
    cases: list[BenchmarkCase],
    record_trial: TrialRecorder | None = None,
    *,
    model_wall_durations_ns: dict[tuple[str, int], int] | None = None,
    model_peak_in_flight: dict[tuple[str, int], int] | None = None,
    monotonic_ns: Callable[[], int] | None = None,
    sleep: Callable[[float], None] | None = None,
    record_resource: ResourceRecorder | None = None,
    resource_samples: list[ResourceSample] | None = None,
    resource_sampler_factory: ResourceSamplerFactory | None = None,
    gpu_collector: GpuCollector | None = None,
    gpu_command_runner: CommandRunner = run_gpu_command,
    gpu_tool_finder: ToolFinder | None = None,
    gpu_command_timeout_seconds: float = GPU_COMMAND_TIMEOUT_SECONDS,
    scorer: Scorer | None = None,
    included_sequence_indices: set[int] | None = None,
    execution_segment_id: str = "initial",
    arrival_offsets_ns: list[int] | None = None,
) -> list[ModelMeasurement]:
    validate_backend_capabilities(backend, benchmark)
    selected_scorer = scorer or create_scorer(
        benchmark.scorer,
        expected_values=[case.expected for case in cases],
    )
    measurements: list[ModelMeasurement] = []
    clock = monotonic_ns or time.monotonic_ns
    wait_for_time = sleep or time.sleep
    collected_resources = resource_samples if resource_samples is not None else []

    def collect_resource(sample: ResourceSample) -> None:
        sample = sample.model_copy(
            update={"execution_segment_id": execution_segment_id}
        )
        collected_resources.append(sample)
        if record_resource is not None:
            record_resource(sample)

    selected_gpu_collector = gpu_collector
    if benchmark.resources.enabled and selected_gpu_collector is None:
        gpu_resolver_options: dict[str, Any] = {
            "command_runner": gpu_command_runner,
            "timeout_seconds": gpu_command_timeout_seconds,
        }
        if gpu_tool_finder is not None:
            gpu_resolver_options["tool_finder"] = gpu_tool_finder
        selected_gpu_collector = resolve_gpu_collector(
            benchmark.resources.gpu_provider,
            **gpu_resolver_options,
        )

    sampler_factory = resource_sampler_factory if benchmark.resources.enabled else None
    if benchmark.resources.enabled and sampler_factory is None:
        sampler_factory = lambda model, concurrency, rate, recorder: ResourceSampler(
            model_name=model,
            client_concurrency=concurrency,
            request_rate_per_second=rate,
            interval_seconds=benchmark.resources.sample_interval_seconds,
            recorder=recorder,
            gpu_collector=selected_gpu_collector,
        )

    concurrency_levels = benchmark.execution.resolved_client_concurrency_levels
    trials_per_level = len(cases) * benchmark.execution.repetitions
    if arrival_offsets_ns is None:
        arrival_offsets_ns = plan_arrivals(benchmark.execution, trials_per_level)
    else:
        validate_schedule(benchmark.execution, trials_per_level, arrival_offsets_ns)
    for model_index, model_name in enumerate(benchmark.models):
        if not cases:
            continue
        for level_index, client_concurrency in enumerate(concurrency_levels):
            plan_index = model_index * len(concurrency_levels) + level_index
            sequence_start = plan_index * trials_per_level + 1
            phase_sequences = set(
                range(sequence_start, sequence_start + trials_per_level)
            )
            if (
                included_sequence_indices is not None
                and not phase_sequences & included_sequence_indices
            ):
                continue
            if benchmark.execution.mode == "warm":
                (
                    model_measurements,
                    measured_wall_duration_ns,
                    peak_in_flight,
                ) = _execute_warm_model(
                    backend,
                    benchmark,
                    cases,
                    model_name,
                    record_trial,
                    sequence_start,
                    client_concurrency,
                    clock,
                    wait_for_time,
                    sampler_factory,
                    collect_resource,
                    selected_scorer,
                    included_sequence_indices,
                    execution_segment_id,
                    arrival_offsets_ns,
                )
            else:
                backend.unload(model_name)
                sampler = _start_resource_sampler(
                    sampler_factory,
                    model_name,
                    client_concurrency,
                    benchmark.execution.resolved_request_rate_per_second,
                    collect_resource,
                )
                measured_started_ns = clock()
                try:
                    model_measurements, peak_in_flight = _measure_model_cases(
                        backend,
                        benchmark,
                        cases,
                        model_name,
                        record_trial,
                        sequence_start,
                        client_concurrency,
                        measured_started_ns,
                        clock,
                        wait_for_time,
                        selected_scorer,
                        included_sequence_indices,
                        execution_segment_id,
                    )
                    measured_wall_duration_ns = max(1, clock() - measured_started_ns)
                except BaseException:
                    _stop_resource_sampler(sampler, suppress_errors=True)
                    raise
                _stop_resource_sampler(sampler)
            measurements.extend(model_measurements)
            if model_wall_durations_ns is not None:
                model_wall_durations_ns[(model_name, client_concurrency)] = (
                    measured_wall_duration_ns
                )
            if model_peak_in_flight is not None and peak_in_flight is not None:
                model_peak_in_flight[(model_name, client_concurrency)] = peak_in_flight

    return measurements


def aggregate_quality(
    measurements: list[ModelMeasurement],
) -> list[ModelQualitySummary]:
    if not measurements:
        return []

    grouped: dict[tuple[str, int], list[ModelMeasurement]] = defaultdict(list)
    for measurement in measurements:
        grouped[(measurement.model_name, measurement.client_concurrency or 1)].append(
            measurement
        )

    summaries: list[ModelQualitySummary] = []
    for (model_name, client_concurrency), model_measurements in grouped.items():
        evaluated_run_count = len(model_measurements)
        correct_run_count = sum(item.is_correct for item in model_measurements)
        absolute_errors = [
            error
            for item in model_measurements
            if item.score_details is not None
            and isinstance(
                error := item.score_details.get("absolute_error"), int | float
            )
            and not isinstance(error, bool)
        ]
        timeout_count = sum(
            item.score_details is not None
            and item.score_details.get("timed_out") is True
            for item in model_measurements
        )
        summaries.append(
            ModelQualitySummary(
                model_name=model_name,
                client_concurrency=client_concurrency,
                evaluated_run_count=evaluated_run_count,
                correct_run_count=correct_run_count,
                accuracy=correct_run_count / evaluated_run_count,
                scorer_identity=model_measurements[0].scorer_identity,
                mean_absolute_error=(
                    mean(absolute_errors) if absolute_errors else None
                ),
                median_absolute_error=(
                    median(absolute_errors) if absolute_errors else None
                ),
                timeout_count=timeout_count,
            )
        )

    return summaries


def describe_trials(values: list[int | float | None]) -> DistributionStatistics | None:
    """Use nearest rank ceil(p*n) for all quantiles; median averages middle pairs."""
    ordered = sorted(value for value in values if value is not None)
    n = len(ordered)
    if not n:
        return None

    def rank(percent: int) -> float:
        return ordered[(percent * n - 1) // 100]

    average = mean(ordered)
    sample_variance = variance(ordered) if n > 1 else None
    deviation = sqrt(sample_variance) if sample_variance is not None else None
    q1, q3 = rank(25), rank(75)
    return DistributionStatistics(
        sample_count=n,
        mean=average,
        median=median(ordered),
        minimum=ordered[0],
        maximum=ordered[-1],
        p50=rank(50),
        p95=rank(95),
        sample_variance=sample_variance,
        sample_standard_deviation=deviation,
        coefficient_of_variation=deviation / average
        if deviation is not None and average
        else None,
        q1=q1,
        q3=q3,
        interquartile_range=q3 - q1,
    )


def trial_statistics(
    measurements: list[ModelMeasurement], records: list[TrialRecord] | None = None
) -> tuple[dict[str, ObservationCounts], dict[str, DistributionStatistics | None]]:
    """Failed requests lack measurements but can still have a scheduling delay."""
    trials = (
        [record.measurement for record in records]
        if records is not None
        else measurements
    )
    observations = {
        name: [getattr(item, name) if item is not None else None for item in trials]
        for name in (
            "client_duration_ns",
            "ttft_ns",
            "ollama_duration_ns",
            "load_duration_ns",
            "prompt_duration_ns",
            "output_duration_ns",
            "prompt_tokens_per_second",
            "output_tokens_per_second",
        )
    }
    observations["scheduling_delay_ns"] = [
        item.scheduling_delay_ns
        for item in (records if records is not None else measurements)
    ]
    counts = {}
    distributions = {}
    for name, values in observations.items():
        stats = describe_trials(values)
        valid = stats.sample_count if stats else 0
        counts[name] = ObservationCounts(
            valid_count=valid, missing_count=len(values) - valid
        )
        distributions[name] = stats
    return counts, distributions


def latency_breakdown(
    measurements: list[ModelMeasurement],
    distributions: dict[str, DistributionStatistics | None],
    backend_name: str,
) -> LatencyBreakdown:
    """Derive paired differences before aggregation, never from percentiles."""
    scheduled: list[int] = []
    residuals: list[int] = []
    differences: list[int] = []
    issues: list[TimingInconsistency] = []
    for item in measurements:
        request = item.client_duration_ns
        if item.scheduled_to_completion_ns is not None:
            scheduled.append(item.scheduled_to_completion_ns)
        if item.ttft_ns is not None and item.ttft_ns > request:
            issues.append(
                TimingInconsistency(
                    sequence_index=item.sequence_index,
                    relationship="ttft_exceeds_request",
                    difference_ns=request - item.ttft_ns,
                )
            )

        total = item.ollama_duration_ns
        if backend_name != "ollama" or total is None:
            continue
        if total > request:
            issues.append(
                TimingInconsistency(
                    sequence_index=item.sequence_index,
                    relationship="backend_exceeds_request",
                    difference_ns=request - total,
                )
            )
        else:
            differences.append(request - total)

        # Only Ollama's distinct load, prompt evaluation and generation phases
        # are additive. Client TTFT and stream spans overlap these phases.
        phases = (
            item.load_duration_ns,
            item.prompt_duration_ns,
            item.output_duration_ns,
        )
        remainder = total - sum(value for value in phases if value is not None)
        if remainder < 0:
            issues.append(
                TimingInconsistency(
                    sequence_index=item.sequence_index,
                    relationship="components_exceed_backend",
                    difference_ns=remainder,
                )
            )
        elif None not in phases:
            residuals.append(remainder)

    def metric(stats: DistributionStatistics | None) -> LatencyMetric | None:
        if stats is None:
            return None
        return LatencyMetric(
            sample_count=stats.sample_count, median=stats.median, p95=stats.p95
        )

    return LatencyBreakdown(
        scheduling_delay_ns=metric(distributions["scheduling_delay_ns"]),
        request_latency_ns=metric(distributions["client_duration_ns"]),
        scheduled_to_completion_ns=metric(describe_trials(scheduled)),
        backend_total_ns=metric(distributions["ollama_duration_ns"]),
        backend_load_ns=metric(distributions["load_duration_ns"]),
        backend_prefill_ns=metric(distributions["prompt_duration_ns"]),
        backend_decoding_ns=metric(distributions["output_duration_ns"]),
        backend_unattributed_ns=metric(describe_trials(residuals)),
        client_minus_backend_ns=metric(describe_trials(differences)),
        inconsistencies=issues,
    )


def streaming_statistics(
    measurements: list[ModelMeasurement],
) -> StreamingStatistics | None:
    """Pool individual gaps within completed responses, not trial percentiles."""
    streams = [m.stream_timing for m in measurements if m.stream_timing is not None]
    counts = describe_trials([s.chunk_count for s in streams])
    if counts is None:
        return None
    return StreamingStatistics(
        chunk_count=counts,
        streaming_duration_ns=describe_trials(
            [s.streaming_duration_ns for s in streams]
        ),
        inter_chunk_latency_ns=describe_trials(
            [gap for s in streams for gap in s.inter_chunk_latencies_ns]
        ),
        estimated_tpot_ns=describe_trials([s.estimated_tpot_ns for s in streams]),
    )


def traffic_statistics(
    items: list[TrialRecord] | list[ModelMeasurement],
) -> TrafficStatistics:
    """Group by planned period across cycles. Failed trials still have delays."""

    def summarize(period: str) -> PeriodStatistics | None:
        trials = [
            item
            for item in items
            if item.traffic_period is not None and item.traffic_period.period == period
        ]
        if not trials:
            return None
        measurements = [
            item.measurement if isinstance(item, TrialRecord) else item
            for item in trials
        ]
        failed = measurements.count(None)
        return PeriodStatistics(
            total_trial_count=len(trials),
            failed_trial_count=failed,
            failure_rate=failed / len(trials),
            client_duration_ns=describe_trials(
                [m.client_duration_ns for m in measurements if m is not None]
            ),
            ttft_ns=describe_trials([m.ttft_ns for m in measurements if m is not None]),
            scheduling_delay_ns=describe_trials(
                [t.scheduling_delay_ns for t in trials]
            ),
        )

    return TrafficStatistics(base=summarize("base"), burst=summarize("burst"))


def aggregate_performance(
    measurements: list[ModelMeasurement],
    model_wall_durations_ns: dict[tuple[str, int], int] | dict[str, int] | None = None,
    model_peak_in_flight: dict[tuple[str, int], int] | None = None,
    records_by_phase: dict[tuple[str, int], list[TrialRecord]] | None = None,
    *,
    backend_name: str = "ollama",
) -> list[ModelPerformanceSummary]:
    if not measurements:
        return []

    grouped: dict[tuple[str, int], list[ModelMeasurement]] = defaultdict(list)
    for measurement in measurements:
        grouped[(measurement.model_name, measurement.client_concurrency or 1)].append(
            measurement
        )

    summaries: list[ModelPerformanceSummary] = []
    for (model_name, client_concurrency), model_measurements in grouped.items():
        measured_wall_duration_ns = None
        if model_wall_durations_ns is not None:
            duration_lookup: Any = model_wall_durations_ns
            measured_wall_duration_ns = duration_lookup.get(
                (model_name, client_concurrency)
            )
            if measured_wall_duration_ns is None:
                measured_wall_duration_ns = duration_lookup.get(model_name)
        if measured_wall_duration_ns is None:
            measured_wall_duration_ns = sum(
                item.client_duration_ns for item in model_measurements
            )
        offered_requests_per_second = next(
            (
                item.request_rate_per_second
                for item in model_measurements
                if item.request_rate_per_second is not None
            ),
            None,
        )
        achieved_requests_per_second = (
            len(model_measurements) / (measured_wall_duration_ns / 1_000_000_000)
            if measured_wall_duration_ns is not None
            else None
        )
        phase_records = (
            records_by_phase[(model_name, client_concurrency)]
            if records_by_phase is not None
            else None
        )
        counts, distributions = trial_statistics(model_measurements, phase_records)
        summaries.append(
            ModelPerformanceSummary(
                latency_breakdown=latency_breakdown(
                    model_measurements, distributions, backend_name
                ),
                streaming=streaming_statistics(model_measurements),
                traffic_periods=traffic_statistics(phase_records or model_measurements)
                if model_measurements[0].traffic_period is not None
                else None,
                model_name=model_name,
                client_concurrency=client_concurrency,
                measured_run_count=len(model_measurements),
                observation_counts=counts,
                **{
                    name: stats.model_dump() if stats else None
                    for name, stats in distributions.items()
                },
                measured_wall_duration_ns=measured_wall_duration_ns,
                completed_trials_per_second=achieved_requests_per_second,
                offered_requests_per_second=offered_requests_per_second,
                realized_scheduled_requests_per_second=realized_scheduled_rate(
                    (item.execution_segment_id, item.scheduled_offset_ns)
                    for item in phase_records or model_measurements
                ),
                achieved_requests_per_second=achieved_requests_per_second,
                peak_in_flight_requests=(
                    model_peak_in_flight.get((model_name, client_concurrency))
                    if model_peak_in_flight is not None
                    else None
                ),
            )
        )

    return summaries


def run_benchmark(
    backend: InferenceBackend,
    benchmark_path: Path,
) -> BenchmarkResult:
    started_at = datetime.now(UTC)
    benchmark = load_benchmark(benchmark_path)
    cases = load_cases(benchmark)
    model_wall_durations_ns: dict[tuple[str, int], int] = {}
    model_peak_in_flight: dict[tuple[str, int], int] = {}
    resource_samples: list[ResourceSample] = []
    measurements = execute_benchmark(
        backend,
        benchmark,
        cases,
        model_wall_durations_ns=model_wall_durations_ns,
        model_peak_in_flight=model_peak_in_flight,
        resource_samples=resource_samples,
    )
    return BenchmarkResult(
        schema_version="1.0",
        started_at=started_at,
        ended_at=datetime.now(UTC),
        benchmark_spec=benchmark,
        cases=cases,
        measurements=measurements,
        quality_summaries=aggregate_quality(measurements),
        performance_summaries=aggregate_performance(
            measurements,
            model_wall_durations_ns,
            model_peak_in_flight,
            backend_name=benchmark.backend.type,
        ),
        resource_summaries=aggregate_resources(resource_samples),
    )


def export_benchmark_result(
    result: BenchmarkResult,
    results_directory: Path = Path("results"),
) -> Path:
    results_directory.mkdir(parents=True, exist_ok=True)
    timestamp = result.ended_at.strftime("%Y%m%dT%H%M%S%fZ")
    output_path = results_directory / f"{result.benchmark_spec.name}-{timestamp}.json"
    output_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return output_path
