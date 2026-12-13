import json
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import mean, median
from threading import Lock
from typing import Any, Literal, Protocol

import httpx
from pydantic import Field, field_validator, model_validator

from themis.config import (
    BenchmarkCase,
    BenchmarkSpec,
    StrictModel,
    load_benchmark,
    load_dataset,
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
from themis.scoring import score_classification_response


# measures individual case for a model
class ModelMeasurement(StrictModel):
    model_name: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    repetition: int = Field(ge=1)
    sequence_index: int = Field(default=1, ge=1)
    client_concurrency: int | None = Field(default=None, ge=1)
    request_rate_per_second: float | None = Field(default=None, gt=0.0)
    scheduled_offset_ns: int | None = Field(default=None, ge=0)
    scheduling_delay_ns: int | None = Field(default=None, ge=0)
    response_text: str
    is_correct: bool

    client_duration_ns: int = Field(gt=0)
    ttft_ns: int | None = Field(default=None, gt=0)
    ollama_duration_ns: int = Field(gt=0)
    load_duration_ns: int = Field(ge=0)

    prompt_token_count: int = Field(ge=0)
    prompt_duration_ns: int = Field(ge=0)
    output_token_count: int = Field(ge=0)
    output_duration_ns: int = Field(ge=0)

    raw_response: dict[str, Any]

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

    @property
    def prompt_tokens_per_second(self) -> float | None:
        if self.prompt_duration_ns == 0:
            return None
        return self.prompt_token_count / (self.prompt_duration_ns / 1_000_000_000)

    @property
    def output_tokens_per_second(self) -> float | None:
        if self.output_duration_ns == 0:
            return None
        return self.output_token_count / (self.output_duration_ns / 1_000_000_000)


class ErrorInformation(StrictModel):
    error_type: str = Field(min_length=1)
    message: str


class TrialRecord(StrictModel):
    schema_version: Literal["1.0"]
    model_name: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    repetition: int = Field(ge=1)
    sequence_index: int = Field(default=1, ge=1)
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
                or self.measurement.client_concurrency != self.client_concurrency
                or self.measurement.request_rate_per_second
                != self.request_rate_per_second
                or self.measurement.scheduled_offset_ns != self.scheduled_offset_ns
                or self.measurement.scheduling_delay_ns != self.scheduling_delay_ns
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


class MetricStatistics(StrictModel):
    mean: float
    median: float


# efficiency
class ModelPerformanceSummary(StrictModel):
    model_name: str = Field(min_length=1)
    client_concurrency: int = Field(default=1, ge=1)
    measured_run_count: int = Field(ge=0)
    client_duration_ns: MetricStatistics
    ttft_ns: MetricStatistics | None = None
    ollama_duration_ns: MetricStatistics
    load_duration_ns: MetricStatistics
    prompt_tokens_per_second: MetricStatistics | None
    output_tokens_per_second: MetricStatistics | None
    measured_wall_duration_ns: int | None = Field(default=None, gt=0)
    completed_trials_per_second: float | None = Field(default=None, ge=0.0)
    failed_run_count: int = Field(default=0, ge=0)
    failure_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    offered_requests_per_second: float | None = Field(default=None, gt=0.0)
    achieved_requests_per_second: float | None = Field(default=None, ge=0.0)
    scheduling_delay_ns: MetricStatistics | None = None
    peak_in_flight_requests: int | None = Field(default=None, ge=1)


# measures complete execution (all models, all cases, all repetitions)
class BenchmarkResult(StrictModel):
    schema_version: Literal["1.0"]
    started_at: datetime
    ended_at: datetime
    benchmark_spec: BenchmarkSpec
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


# protocol defines an interface by listing the methods an object must implement (smth like traits)
class Response(Protocol):
    def raise_for_status(self) -> None: ...

    def json(self) -> Any: ...

    def iter_lines(self) -> Any: ...


class HttpClient(Protocol):
    def post(
        self,
        url: str,
        *,
        json: dict[str, Any],
        timeout: float,
    ) -> Response: ...

    def stream(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any],
        timeout: float,
    ) -> Any: ...


class PhaseResourceSampler(Protocol):
    def start(self) -> None: ...

    def stop(self) -> None: ...


ResourceSamplerFactory = Callable[
    [str, int, float | None, ResourceRecorder], PhaseResourceSampler
]


def create_ollama_client(benchmark: BenchmarkSpec) -> httpx.Client:
    return httpx.Client(timeout=benchmark.request_timeout_seconds)


def unload_model(
    client: HttpClient,
    benchmark: BenchmarkSpec,
    model_name: str,
) -> None:
    """Unload a model without recording or timing a benchmark measurement."""
    response = client.post(
        benchmark.ollama_generate_url,
        json={"model": model_name, "keep_alive": 0},
        timeout=benchmark.request_timeout_seconds,
    )
    response.raise_for_status()


def _inference_request_body(
    benchmark: BenchmarkSpec,
    case: BenchmarkCase,
    model_name: str,
) -> dict[str, Any]:
    keep_alive = 0 if benchmark.execution.mode == "cold" else -1
    return {
        "model": model_name,
        "prompt": benchmark.prompt_template.format(input=case.input),
        "stream": benchmark.response_mode == "streaming",
        "keep_alive": keep_alive,
        "options": {
            "temperature": benchmark.generation.temperature,
            "num_predict": benchmark.generation.max_output_tokens,
            "num_ctx": benchmark.generation.context_length,
        },
    }


def _warm_up_model(
    client: HttpClient,
    benchmark: BenchmarkSpec,
    case: BenchmarkCase,
    model_name: str,
) -> None:
    request_body = _inference_request_body(benchmark, case, model_name)
    if benchmark.response_mode == "streaming":
        _request_streaming_model(client, benchmark, request_body, measure=False)
        return
    response = client.post(
        benchmark.ollama_generate_url,
        json=request_body,
        timeout=benchmark.request_timeout_seconds,
    )
    response.raise_for_status()


def _request_model(
    client: HttpClient,
    benchmark: BenchmarkSpec,
    case: BenchmarkCase,
    model_name: str,
) -> tuple[dict[str, Any], int, int | None]:
    request_body = _inference_request_body(benchmark, case, model_name)
    if benchmark.response_mode == "streaming":
        return _request_streaming_model(client, benchmark, request_body)

    started_ns = time.perf_counter_ns()
    response = client.post(
        benchmark.ollama_generate_url,
        json=request_body,
        timeout=benchmark.request_timeout_seconds,
    )
    client_duration_ns = max(1, time.perf_counter_ns() - started_ns)
    response.raise_for_status()
    return response.json(), client_duration_ns, None


def _request_streaming_model(
    client: HttpClient,
    benchmark: BenchmarkSpec,
    request_body: dict[str, Any],
    *,
    measure: bool = True,
) -> tuple[dict[str, Any], int, int | None]:
    started_ns = time.perf_counter_ns() if measure else None
    chunks: list[dict[str, Any]] = []
    response_parts: list[str] = []
    ttft_ns: int | None = None
    final_chunk: dict[str, Any] | None = None

    with client.stream(
        "POST",
        benchmark.ollama_generate_url,
        json=request_body,
        timeout=benchmark.request_timeout_seconds,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            if not isinstance(chunk, dict):
                raise TypeError("Ollama stream chunk must be a JSON object")
            chunks.append(chunk)
            if "error" in chunk:
                raise RuntimeError(f"Ollama streaming error: {chunk['error']}")
            output = chunk.get("response", "")
            if not isinstance(output, str):
                raise TypeError("Ollama stream response chunk must be a string")
            if output:
                if ttft_ns is None and started_ns is not None:
                    ttft_ns = max(1, time.perf_counter_ns() - started_ns)
                response_parts.append(output)
            if chunk.get("done") is True:
                final_chunk = chunk
                break

    client_duration_ns = (
        max(1, time.perf_counter_ns() - started_ns) if started_ns is not None else 1
    )
    if final_chunk is None:
        raise ValueError("Ollama stream ended without a final done chunk")

    result = {
        **final_chunk,
        "response": "".join(response_parts),
        "stream_chunks": chunks,
    }
    return result, client_duration_ns, ttft_ns


def run_model(
    client: HttpClient,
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
) -> ModelMeasurement:
    started_at = datetime.now(UTC)
    try:
        result, client_duration_ns, ttft_ns = _request_model(
            client, benchmark, case, model_name
        )
        response_text = result["response"]
        measurement = ModelMeasurement(
            model_name=model_name,
            case_id=case.id,
            repetition=repetition,
            sequence_index=sequence_index,
            client_concurrency=client_concurrency,
            request_rate_per_second=request_rate_per_second,
            scheduled_offset_ns=scheduled_offset_ns,
            scheduling_delay_ns=scheduling_delay_ns,
            response_text=response_text,
            is_correct=score_classification_response(response_text, case.expected),
            client_duration_ns=client_duration_ns,
            ttft_ns=ttft_ns,
            ollama_duration_ns=result["total_duration"],
            load_duration_ns=result["load_duration"],
            prompt_token_count=result["prompt_eval_count"],
            prompt_duration_ns=result["prompt_eval_duration"],
            output_token_count=result["eval_count"],
            output_duration_ns=result["eval_duration"],
            raw_response=result,
        )
    except Exception as error:
        if record_trial is not None:
            failed_record = TrialRecord(
                schema_version="1.0",
                model_name=model_name,
                case_id=case.id,
                repetition=repetition,
                sequence_index=sequence_index,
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
                schema_version="1.0",
                model_name=model_name,
                case_id=case.id,
                repetition=repetition,
                sequence_index=sequence_index,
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
    client: HttpClient,
    benchmark: BenchmarkSpec,
    cases: list[BenchmarkCase],
    model_name: str,
    record_trial: TrialRecorder | None,
    sequence_start: int,
    client_concurrency: int,
    measured_started_ns: int,
    monotonic_ns: Callable[[], int],
    sleep: Callable[[float], None],
) -> tuple[list[ModelMeasurement], int | None]:
    jobs: list[tuple[int, BenchmarkCase, int]] = []
    sequence_index = sequence_start
    for case in cases:
        for repetition in range(1, benchmark.execution.repetitions + 1):
            jobs.append((sequence_index, case, repetition))
            sequence_index += 1

    if benchmark.execution.request_rate_per_second is not None:
        return _measure_rate_limited_jobs(
            client,
            benchmark,
            model_name,
            record_trial,
            jobs,
            client_concurrency,
            measured_started_ns,
            monotonic_ns,
            sleep,
        )

    if client_concurrency == 1:
        measurements: list[ModelMeasurement] = []
        for job_sequence, case, repetition in jobs:
            measurements.append(
                run_model(
                    client,
                    benchmark,
                    case,
                    model_name,
                    repetition,
                    record_trial,
                    job_sequence,
                    client_concurrency,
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
                client,
                benchmark,
                case,
                model_name,
                repetition,
                synchronized_recorder,
                job_sequence,
                client_concurrency,
            )
            for job_sequence, case, repetition in jobs
        ]
        return [future.result() for future in futures], None


def _measure_rate_limited_jobs(
    client: HttpClient,
    benchmark: BenchmarkSpec,
    model_name: str,
    record_trial: TrialRecorder | None,
    jobs: list[tuple[int, BenchmarkCase, int]],
    client_concurrency: int,
    measured_started_ns: int,
    monotonic_ns: Callable[[], int],
    sleep: Callable[[float], None],
) -> tuple[list[ModelMeasurement], int]:
    request_rate = benchmark.execution.request_rate_per_second
    if request_rate is None:
        raise ValueError("request rate is required for rate-limited execution")

    synchronized_recorder = (
        _SynchronizedTrialRecorder(record_trial) if record_trial is not None else None
    )
    interval_ns = 1_000_000_000 / request_rate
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

            scheduled_offset_ns = round(job_index * interval_ns)
            scheduled_at_ns = measured_started_ns + scheduled_offset_ns
            now_ns = monotonic_ns()
            if now_ns < scheduled_at_ns:
                sleep((scheduled_at_ns - now_ns) / 1_000_000_000)
            scheduling_delay_ns = max(0, monotonic_ns() - scheduled_at_ns)

            future = executor.submit(
                run_model,
                client,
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
            )
            futures.append(future)
            pending.add(future)
            peak_in_flight = max(peak_in_flight, len(pending))

        return [future.result() for future in futures], peak_in_flight


def _execute_warm_model(
    client: HttpClient,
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
) -> tuple[list[ModelMeasurement], int, int | None]:
    unload_model(client, benchmark, model_name)
    try:
        for _ in range(benchmark.execution.warmup_runs):
            _warm_up_model(client, benchmark, cases[0], model_name)
        sampler = _start_resource_sampler(
            resource_sampler_factory,
            model_name,
            client_concurrency,
            benchmark.execution.request_rate_per_second,
            record_resource,
        )
        measured_started_ns = monotonic_ns()
        try:
            measurements, peak_in_flight = _measure_model_cases(
                client,
                benchmark,
                cases,
                model_name,
                record_trial,
                sequence_start,
                client_concurrency,
                measured_started_ns,
                monotonic_ns,
                sleep,
            )
            measured_wall_duration_ns = max(1, monotonic_ns() - measured_started_ns)
        except BaseException:
            _stop_resource_sampler(sampler, suppress_errors=True)
            raise
        _stop_resource_sampler(sampler)
    except Exception:
        # Cleanup is best-effort when benchmark work has already failed; the
        # original error is the actionable cause and must remain visible.
        with suppress(Exception):
            unload_model(client, benchmark, model_name)
        raise

    unload_model(client, benchmark, model_name)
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
    client: HttpClient,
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
) -> list[ModelMeasurement]:
    measurements: list[ModelMeasurement] = []
    clock = monotonic_ns or time.monotonic_ns
    wait_for_time = sleep or time.sleep
    collected_resources = resource_samples if resource_samples is not None else []

    def collect_resource(sample: ResourceSample) -> None:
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
    for model_index, model_name in enumerate(benchmark.models):
        if not cases:
            continue
        for level_index, client_concurrency in enumerate(concurrency_levels):
            plan_index = model_index * len(concurrency_levels) + level_index
            sequence_start = plan_index * trials_per_level + 1
            if benchmark.execution.mode == "warm":
                (
                    model_measurements,
                    measured_wall_duration_ns,
                    peak_in_flight,
                ) = _execute_warm_model(
                    client,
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
                )
            else:
                unload_model(client, benchmark, model_name)
                sampler = _start_resource_sampler(
                    sampler_factory,
                    model_name,
                    client_concurrency,
                    benchmark.execution.request_rate_per_second,
                    collect_resource,
                )
                measured_started_ns = clock()
                try:
                    model_measurements, peak_in_flight = _measure_model_cases(
                        client,
                        benchmark,
                        cases,
                        model_name,
                        record_trial,
                        sequence_start,
                        client_concurrency,
                        measured_started_ns,
                        clock,
                        wait_for_time,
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
        summaries.append(
            ModelQualitySummary(
                model_name=model_name,
                client_concurrency=client_concurrency,
                evaluated_run_count=evaluated_run_count,
                correct_run_count=correct_run_count,
                accuracy=correct_run_count / evaluated_run_count,
            )
        )

    return summaries


def _metric_statistics(values: list[int | float]) -> MetricStatistics:
    return MetricStatistics(mean=mean(values), median=median(values))


def _optional_metric_statistics(
    values: list[float | None],
) -> MetricStatistics | None:
    valid_values = [value for value in values if value is not None]
    if not valid_values:
        return None
    return _metric_statistics(valid_values)


def aggregate_performance(
    measurements: list[ModelMeasurement],
    model_wall_durations_ns: dict[tuple[str, int], int] | dict[str, int] | None = None,
    model_peak_in_flight: dict[tuple[str, int], int] | None = None,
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
        summaries.append(
            ModelPerformanceSummary(
                model_name=model_name,
                client_concurrency=client_concurrency,
                measured_run_count=len(model_measurements),
                client_duration_ns=_metric_statistics(
                    [item.client_duration_ns for item in model_measurements]
                ),
                ttft_ns=_optional_metric_statistics(
                    [item.ttft_ns for item in model_measurements]
                ),
                ollama_duration_ns=_metric_statistics(
                    [item.ollama_duration_ns for item in model_measurements]
                ),
                load_duration_ns=_metric_statistics(
                    [item.load_duration_ns for item in model_measurements]
                ),
                prompt_tokens_per_second=_optional_metric_statistics(
                    [item.prompt_tokens_per_second for item in model_measurements]
                ),
                output_tokens_per_second=_optional_metric_statistics(
                    [item.output_tokens_per_second for item in model_measurements]
                ),
                measured_wall_duration_ns=measured_wall_duration_ns,
                completed_trials_per_second=achieved_requests_per_second,
                offered_requests_per_second=offered_requests_per_second,
                achieved_requests_per_second=achieved_requests_per_second,
                scheduling_delay_ns=_optional_metric_statistics(
                    [item.scheduling_delay_ns for item in model_measurements]
                ),
                peak_in_flight_requests=(
                    model_peak_in_flight.get((model_name, client_concurrency))
                    if model_peak_in_flight is not None
                    else None
                ),
            )
        )

    return summaries


def run_benchmark(
    client: HttpClient,
    benchmark_path: Path,
) -> BenchmarkResult:
    started_at = datetime.now(UTC)
    benchmark = load_benchmark(benchmark_path)
    cases = load_dataset(Path(benchmark.dataset))
    model_wall_durations_ns: dict[tuple[str, int], int] = {}
    model_peak_in_flight: dict[tuple[str, int], int] = {}
    resource_samples: list[ResourceSample] = []
    measurements = execute_benchmark(
        client,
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
            measurements, model_wall_durations_ns, model_peak_in_flight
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
