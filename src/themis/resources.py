import csv
import json
import re
import shutil
import subprocess
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from io import StringIO
from statistics import mean
from threading import Event, Thread
from typing import Any, Literal, Protocol

import psutil
from pydantic import Field, field_validator, model_validator

from themis.config import StrictModel

GPU_COMMAND_TIMEOUT_SECONDS = 5.0
MEBIBYTE = 1_048_576


class GpuDeviceSample(StrictModel):
    device_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    utilization_percent: float = Field(ge=0.0, le=100.0)
    vram_used_bytes: int = Field(ge=0)
    vram_total_bytes: int = Field(gt=0)

    @model_validator(mode="after")
    def used_vram_does_not_exceed_total(self) -> "GpuDeviceSample":
        if self.vram_used_bytes > self.vram_total_bytes:
            raise ValueError("GPU VRAM used cannot exceed total VRAM")
        return self


class ResourceSample(StrictModel):
    schema_version: Literal["1.0"]
    timestamp: datetime
    model_name: str = Field(min_length=1)
    execution_segment_id: str = Field(default="initial", min_length=1)
    client_concurrency: int = Field(ge=1)
    request_rate_per_second: float | None = Field(default=None, gt=0.0)
    scope: Literal["benchmark_host"] = "benchmark_host"
    system_cpu_percent: float = Field(ge=0.0, le=100.0)
    system_ram_used_bytes: int = Field(ge=0)
    process_rss_bytes: int = Field(ge=0)
    gpu_devices: list[GpuDeviceSample] = Field(default_factory=list)

    @field_validator("timestamp")
    @classmethod
    def timestamp_is_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ValueError("resource timestamp must be timezone-aware UTC")
        return value

    @field_validator("gpu_devices")
    @classmethod
    def gpu_device_ids_are_unique(
        cls, devices: list[GpuDeviceSample]
    ) -> list[GpuDeviceSample]:
        device_ids = [device.device_id for device in devices]
        if len(device_ids) != len(set(device_ids)):
            raise ValueError("GPU device IDs must be unique within a sample")
        return devices


class ResourceMetricSummary(StrictModel):
    mean: float = Field(ge=0.0)
    peak: float = Field(ge=0.0)


class GpuDeviceSummary(StrictModel):
    device_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    sample_count: int = Field(ge=1)
    utilization_percent: ResourceMetricSummary
    vram_used_bytes: ResourceMetricSummary
    vram_total_bytes: ResourceMetricSummary


class ResourcePhaseSummary(StrictModel):
    model_name: str = Field(min_length=1)
    client_concurrency: int = Field(ge=1)
    request_rate_per_second: float | None = Field(default=None, gt=0.0)
    scope: Literal["benchmark_host"] = "benchmark_host"
    sample_count: int = Field(ge=1)
    system_cpu_percent: ResourceMetricSummary
    system_ram_used_bytes: ResourceMetricSummary
    process_rss_bytes: ResourceMetricSummary
    gpu_devices: list[GpuDeviceSummary] = Field(default_factory=list)


class ResourceCollector(Protocol):
    def __call__(self) -> tuple[float, int, int]: ...


class GpuCollector(Protocol):
    def __call__(self) -> list[GpuDeviceSample]: ...


CommandRunner = Callable[[Sequence[str], float], str]
ToolFinder = Callable[[str], str | None]
ResourceRecorder = Callable[[ResourceSample], None]
Waiter = Callable[[Event, float], bool]


def run_gpu_command(command: Sequence[str], timeout_seconds: float) -> str:
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"GPU query timed out after {timeout_seconds:g} seconds: {command[0]}"
        ) from error
    except (OSError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", None) or str(error)
        raise RuntimeError(f"GPU query failed for {command[0]}: {detail}") from error
    return completed.stdout


class NvidiaSmiCollector:
    def __init__(
        self,
        executable: str,
        command_runner: CommandRunner = run_gpu_command,
        timeout_seconds: float = GPU_COMMAND_TIMEOUT_SECONDS,
    ) -> None:
        self._command = (
            executable,
            "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        )
        self._command_runner = command_runner
        self._timeout_seconds = timeout_seconds

    def __call__(self) -> list[GpuDeviceSample]:
        output = self._command_runner(self._command, self._timeout_seconds)
        devices: list[GpuDeviceSample] = []
        for row in csv.reader(StringIO(output)):
            if not row or all(not value.strip() for value in row):
                continue
            if len(row) != 5:
                raise ValueError("unexpected nvidia-smi GPU query output")
            device_id, name, utilization, used_mib, total_mib = (
                value.strip() for value in row
            )
            devices.append(
                GpuDeviceSample(
                    device_id=device_id,
                    name=name,
                    utilization_percent=_parse_number(utilization),
                    vram_used_bytes=round(_parse_number(used_mib) * MEBIBYTE),
                    vram_total_bytes=round(_parse_number(total_mib) * MEBIBYTE),
                )
            )
        return _require_devices(devices, "nvidia-smi")


class AmdSmiCollector:
    def __init__(
        self,
        executable: str,
        command_runner: CommandRunner = run_gpu_command,
        timeout_seconds: float = GPU_COMMAND_TIMEOUT_SECONDS,
    ) -> None:
        self._metric_command = (executable, "metric", "--json")
        self._static_command = (executable, "static", "--json")
        self._command_runner = command_runner
        self._timeout_seconds = timeout_seconds

    def __call__(self) -> list[GpuDeviceSample]:
        metric_document = _load_json_command(
            self._command_runner(self._metric_command, self._timeout_seconds),
            "amd-smi",
        )
        static_document = _load_json_command(
            self._command_runner(self._static_command, self._timeout_seconds),
            "amd-smi",
        )
        metrics = _device_documents(metric_document)
        static = _device_documents(static_document)
        device_count = max(len(metrics), len(static))
        devices = [
            _parse_amd_device(
                {
                    "metric": metrics[index] if index < len(metrics) else {},
                    "static": static[index] if index < len(static) else {},
                },
                str(index),
            )
            for index in range(device_count)
        ]
        return _require_devices(devices, "amd-smi")


class RocmSmiCollector:
    def __init__(
        self,
        executable: str,
        command_runner: CommandRunner = run_gpu_command,
        timeout_seconds: float = GPU_COMMAND_TIMEOUT_SECONDS,
    ) -> None:
        self._command = (
            executable,
            "--showuniqueid",
            "--showproductname",
            "--showuse",
            "--showmeminfo",
            "vram",
            "--json",
        )
        self._command_runner = command_runner
        self._timeout_seconds = timeout_seconds

    def __call__(self) -> list[GpuDeviceSample]:
        document = _load_json_command(
            self._command_runner(self._command, self._timeout_seconds), "rocm-smi"
        )
        if not isinstance(document, dict):
            raise TypeError("unexpected rocm-smi GPU query output")
        devices = [
            _parse_rocm_device(device_id, item)
            for device_id, item in document.items()
            if isinstance(item, dict)
        ]
        return _require_devices(devices, "rocm-smi")


GpuCollectorType = type[NvidiaSmiCollector | AmdSmiCollector | RocmSmiCollector]


def resolve_gpu_collector(
    provider: Literal["none", "auto", "nvidia", "amd"],
    *,
    command_runner: CommandRunner = run_gpu_command,
    tool_finder: ToolFinder = shutil.which,
    timeout_seconds: float = GPU_COMMAND_TIMEOUT_SECONDS,
) -> GpuCollector | None:
    if timeout_seconds <= 0:
        raise ValueError("GPU command timeout must be positive")
    if provider == "none":
        return None

    candidates: list[tuple[str, GpuCollectorType]]
    if provider == "nvidia":
        candidates = [("nvidia-smi", NvidiaSmiCollector)]
    elif provider == "amd":
        candidates = [("amd-smi", AmdSmiCollector), ("rocm-smi", RocmSmiCollector)]
    else:
        candidates = [
            ("nvidia-smi", NvidiaSmiCollector),
            ("amd-smi", AmdSmiCollector),
            ("rocm-smi", RocmSmiCollector),
        ]

    failures: list[str] = []
    for tool, collector_type in candidates:
        executable = tool_finder(tool)
        if executable is None:
            failures.append(f"{tool} is not installed")
            continue
        collector = collector_type(executable, command_runner, timeout_seconds)
        try:
            collector()
        except (RuntimeError, TypeError, ValueError) as error:
            failures.append(f"{tool}: {error}")
            continue
        return collector

    if provider == "auto":
        return None
    raise RuntimeError(
        f"configured GPU provider {provider!r} is unavailable: " + "; ".join(failures)
    )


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
        gpu_collector: GpuCollector | None = None,
        timestamp: Callable[[], datetime] | None = None,
        waiter: Waiter | None = None,
    ) -> None:
        self._model_name = model_name
        self._client_concurrency = client_concurrency
        self._request_rate_per_second = request_rate_per_second
        self._interval_seconds = interval_seconds
        self._recorder = recorder
        self._collector = collector or PsutilResourceCollector()
        self._gpu_collector = gpu_collector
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
                gpu_devices = self._gpu_collector() if self._gpu_collector else []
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
                        gpu_devices=gpu_devices,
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
                gpu_devices=_aggregate_gpu_devices(phase_samples),
            )
        )
    return summaries


def _aggregate_gpu_devices(samples: list[ResourceSample]) -> list[GpuDeviceSummary]:
    grouped: dict[str, list[GpuDeviceSample]] = defaultdict(list)
    for sample in samples:
        for device in sample.gpu_devices:
            grouped[device.device_id].append(device)
    summaries: list[GpuDeviceSummary] = []
    for device_id, devices in grouped.items():
        utilization = [device.utilization_percent for device in devices]
        used = [device.vram_used_bytes for device in devices]
        total = [device.vram_total_bytes for device in devices]
        summaries.append(
            GpuDeviceSummary(
                device_id=device_id,
                name=devices[0].name,
                sample_count=len(devices),
                utilization_percent=ResourceMetricSummary(
                    mean=mean(utilization), peak=max(utilization)
                ),
                vram_used_bytes=ResourceMetricSummary(mean=mean(used), peak=max(used)),
                vram_total_bytes=ResourceMetricSummary(
                    mean=mean(total), peak=max(total)
                ),
            )
        )
    return summaries


def _parse_number(value: Any) -> float:
    if isinstance(value, bool):
        raise TypeError("GPU metric must be numeric")
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", value.replace(",", ""))
        if match:
            return float(match.group())
    raise ValueError(f"GPU metric is not numeric: {value!r}")


def _parse_bytes(value: Any) -> int:
    number = _parse_number(value)
    text = str(value).casefold()
    if "gib" in text or "gb" in text:
        number *= 1024**3
    elif "mib" in text or "mb" in text:
        number *= MEBIBYTE
    elif "kib" in text or "kb" in text:
        number *= 1024
    return round(number)


def _load_json_command(output: str, tool: str) -> Any:
    try:
        return json.loads(output)
    except json.JSONDecodeError as error:
        raise ValueError(f"{tool} returned malformed JSON") from error


def _require_devices(
    devices: list[GpuDeviceSample], tool: str
) -> list[GpuDeviceSample]:
    if not devices:
        raise ValueError(f"{tool} did not report any GPU devices")
    return devices


def _normalized_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")


def _find_value(document: Any, aliases: set[str]) -> Any:
    if isinstance(document, dict):
        for key, value in document.items():
            if _normalized_key(str(key)) in aliases:
                return value
        for value in document.values():
            found = _find_value(value, aliases)
            if found is not None:
                return found
    elif isinstance(document, list):
        for value in document:
            found = _find_value(value, aliases)
            if found is not None:
                return found
    return None


def _device_documents(document: Any) -> list[dict[str, Any]]:
    if isinstance(document, list):
        return [item for item in document if isinstance(item, dict)]
    if not isinstance(document, dict):
        return []
    for key in ("gpu_data", "gpus", "devices"):
        value = document.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    device_values = [
        value
        for key, value in document.items()
        if _normalized_key(str(key)).startswith(("gpu", "card"))
        and isinstance(value, dict)
    ]
    return device_values or [document]


def _parse_amd_device(document: dict[str, Any], fallback_id: str) -> GpuDeviceSample:
    device_id = _find_value(document, {"gpu", "gpu_id", "device", "device_id", "index"})
    name = _find_value(document, {"name", "market_name", "product_name", "card_series"})
    utilization = _find_value(
        document,
        {"gfx_activity", "gpu_util", "gpu_use_percent", "utilization", "gpu_activity"},
    )
    used = _find_value(
        document,
        {"vram_used", "used_vram", "vram_used_bytes", "vram_used_memory_b"},
    )
    total = _find_value(
        document,
        {"vram_total", "total_vram", "vram_total_bytes", "vram_total_memory_b"},
    )
    if name is None or utilization is None or used is None or total is None:
        raise ValueError("amd-smi output is missing required GPU metrics")
    return GpuDeviceSample(
        device_id=str(device_id if device_id is not None else fallback_id),
        name=str(name),
        utilization_percent=_parse_number(utilization),
        vram_used_bytes=_parse_bytes(used),
        vram_total_bytes=_parse_bytes(total),
    )


def _parse_rocm_device(device_id: str, document: dict[str, Any]) -> GpuDeviceSample:
    name = _find_value(document, {"card_series", "card_model", "product_name"})
    unique_id = _find_value(document, {"unique_id"})
    utilization = _find_value(document, {"gpu_use", "gpu_use_percent"})
    used = _find_value(document, {"vram_total_used_memory_b", "vram_used_memory_b"})
    total = _find_value(document, {"vram_total_memory_b"})
    if name is None or utilization is None or used is None or total is None:
        raise ValueError("rocm-smi output is missing required GPU metrics")
    return GpuDeviceSample(
        device_id=str(unique_id if unique_id is not None else device_id),
        name=str(name),
        utilization_percent=_parse_number(utilization),
        vram_used_bytes=_parse_bytes(used),
        vram_total_bytes=_parse_bytes(total),
    )
