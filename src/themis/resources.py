from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from statistics import mean
from threading import Event, Thread
from typing import Literal, Protocol

import psutil
from pydantic import Field, field_validator

from themis.config import StrictModel


class ResourceSample(StrictModel):
    schema_version: Literal["1.0"]
    timestamp: datetime
    model_name: str = Field(min_length=1)
    client_concurrency: int = Field(ge=1)
    request_rate_per_second: float | None = Field(default=None, gt=0.0)
    scope: Literal["benchmark_host"] = "benchmark_host"
    system_cpu_percent: float = Field(ge=0.0, le=100.0)
    system_ram_used_bytes: int = Field(ge=0)
    process_rss_bytes: int = Field(ge=0)

    @field_validator("timestamp")
    @classmethod
    def timestamp_is_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ValueError("resource timestamp must be timezone-aware UTC")
        return value


class ResourceMetricSummary(StrictModel):
    mean: float = Field(ge=0.0)
    peak: float = Field(ge=0.0)


class ResourcePhaseSummary(StrictModel):
    model_name: str = Field(min_length=1)
    client_concurrency: int = Field(ge=1)
    request_rate_per_second: float | None = Field(default=None, gt=0.0)
    scope: Literal["benchmark_host"] = "benchmark_host"
    sample_count: int = Field(ge=1)
    system_cpu_percent: ResourceMetricSummary
    system_ram_used_bytes: ResourceMetricSummary
    process_rss_bytes: ResourceMetricSummary


class ResourceCollector(Protocol):
    def __call__(self) -> tuple[float, int, int]: ...


ResourceRecorder = Callable[[ResourceSample], None]
Waiter = Callable[[Event, float], bool]


class PsutilResourceCollector:
    def __init__(self) -> None:
        self._process = psutil.Process()
        psutil.cpu_percent(interval=None)

    def __call__(self) -> tuple[float, int, int]:
        return (
            psutil.cpu_percent(interval=None),
            psutil.virtual_memory().used,
            self._process.memory_info().rss,
        )


class ResourceSampler:
    """Collect benchmark-host resources on one background thread."""

    def __init__(
        self,
        *,
        model_name: str,
        client_concurrency: int,
        request_rate_per_second: float | None,
        interval_seconds: float,
        recorder: ResourceRecorder,
        collector: ResourceCollector | None = None,
        timestamp: Callable[[], datetime] | None = None,
        waiter: Waiter | None = None,
    ) -> None:
        self._model_name = model_name
        self._client_concurrency = client_concurrency
        self._request_rate_per_second = request_rate_per_second
        self._interval_seconds = interval_seconds
        self._recorder = recorder
        self._collector = collector or PsutilResourceCollector()
        self._timestamp = timestamp or (lambda: datetime.now(UTC))
        self._waiter = waiter or (lambda event, timeout: event.wait(timeout))
        self._stop_event = Event()
        self._ready_event = Event()
        self._thread = Thread(
            target=self._run,
            name="themis-resource-sampler",
            daemon=True,
        )
        self._error: BaseException | None = None

    def start(self) -> None:
        self._thread.start()
        self._ready_event.wait()
        if self._error is not None:
            raise self._error

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join()
        if self._error is not None:
            raise self._error

    def _run(self) -> None:
        try:
            while not self._stop_event.is_set():
                cpu_percent, ram_used_bytes, rss_bytes = self._collector()
                self._recorder(
                    ResourceSample(
                        schema_version="1.0",
                        timestamp=self._timestamp(),
                        model_name=self._model_name,
                        client_concurrency=self._client_concurrency,
                        request_rate_per_second=self._request_rate_per_second,
                        system_cpu_percent=cpu_percent,
                        system_ram_used_bytes=ram_used_bytes,
                        process_rss_bytes=rss_bytes,
                    )
                )
                self._ready_event.set()
                if self._waiter(self._stop_event, self._interval_seconds):
                    break
        except Exception as error:  # noqa: BLE001 - thread boundary reports on stop.
            self._error = error
            self._stop_event.set()
            self._ready_event.set()


def aggregate_resources(samples: list[ResourceSample]) -> list[ResourcePhaseSummary]:
    grouped: dict[tuple[str, int, float | None], list[ResourceSample]] = defaultdict(
        list
    )
    for sample in samples:
        grouped[
            (
                sample.model_name,
                sample.client_concurrency,
                sample.request_rate_per_second,
            )
        ].append(sample)

    summaries: list[ResourcePhaseSummary] = []
    for (model_name, concurrency, request_rate), phase_samples in grouped.items():
        cpu_values = [sample.system_cpu_percent for sample in phase_samples]
        ram_values = [sample.system_ram_used_bytes for sample in phase_samples]
        rss_values = [sample.process_rss_bytes for sample in phase_samples]
        summaries.append(
            ResourcePhaseSummary(
                model_name=model_name,
                client_concurrency=concurrency,
                request_rate_per_second=request_rate,
                sample_count=len(phase_samples),
                system_cpu_percent=ResourceMetricSummary(
                    mean=mean(cpu_values), peak=max(cpu_values)
                ),
                system_ram_used_bytes=ResourceMetricSummary(
                    mean=mean(ram_values), peak=max(ram_values)
                ),
                process_rss_bytes=ResourceMetricSummary(
                    mean=mean(rss_values), peak=max(rss_values)
                ),
            )
        )
    return summaries
