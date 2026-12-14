import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from typing import Any

import pytest
from pydantic import ValidationError

from themis.config import BenchmarkCase, BenchmarkSpec, ResourceConfig
from themis.ollama import OllamaBackend
from themis.persistence import RunPersistence, load_resource_samples
from themis.reporting import generate_stored_run_report, render_benchmark_report
from themis.resources import (
    MEBIBYTE,
    AmdSmiCollector,
    GpuDeviceSample,
    NvidiaSmiCollector,
    ResourceSample,
    ResourceSampler,
    RocmSmiCollector,
    aggregate_resources,
    resolve_gpu_collector,
    run_gpu_command,
)
from themis.runner import execute_benchmark

NVIDIA_OUTPUT = "0, NVIDIA A, 25, 100, 1000\n1, NVIDIA B, 75, 200, 2000\n"
AMD_OUTPUT = json.dumps(
    {
        "gpu_data": [
            {
                "gpu_id": 0,
                "asic": {"market_name": "AMD A"},
                "usage": {"gfx_activity": 40},
                "vram": {"used_vram": "1 GiB", "total_vram": "8 GiB"},
            }
        ]
    }
)
ROCM_OUTPUT = json.dumps(
    {
        "card0": {
            "Unique ID": "gpu-0",
            "Card series": "AMD B",
            "GPU use (%)": "60",
            "VRAM Total Used Memory (B)": "1024",
            "VRAM Total Memory (B)": "8192",
        }
    }
)


@pytest.mark.parametrize("provider", ["none", "auto", "nvidia", "amd"])
def test_resource_config_accepts_gpu_provider(provider: str) -> None:
    config = ResourceConfig.model_validate(
        {"enabled": True, "sample_interval_seconds": 0.5, "gpu_provider": provider}
    )

    assert config.gpu_provider == provider


def test_resource_config_defaults_gpu_provider_to_none() -> None:
    assert ResourceConfig().gpu_provider == "none"


def test_resource_config_rejects_unknown_gpu_provider() -> None:
    with pytest.raises(ValidationError):
        ResourceConfig.model_validate({"gpu_provider": "intel"})


def test_nvidia_collector_parses_multiple_devices_and_timeout() -> None:
    calls: list[tuple[list[str], float]] = []

    def run(command: Any, timeout: float) -> str:
        calls.append((list(command), timeout))
        return NVIDIA_OUTPUT

    devices = NvidiaSmiCollector("/bin/nvidia-smi", run, 2.5)()

    assert calls[0][1] == 2.5
    assert "--format=csv,noheader,nounits" in calls[0][0]
    assert [device.device_id for device in devices] == ["0", "1"]
    assert devices[0].utilization_percent == 25
    assert devices[0].vram_used_bytes == 100 * MEBIBYTE
    assert devices[1].vram_total_bytes == 2000 * MEBIBYTE


def test_amd_collectors_parse_machine_readable_output() -> None:
    amd_devices = AmdSmiCollector("amd-smi", lambda command, timeout: AMD_OUTPUT)()
    rocm_devices = RocmSmiCollector("rocm-smi", lambda command, timeout: ROCM_OUTPUT)()

    assert amd_devices == [
        GpuDeviceSample(
            device_id="0",
            name="AMD A",
            utilization_percent=40,
            vram_used_bytes=1024**3,
            vram_total_bytes=8 * 1024**3,
        )
    ]
    assert rocm_devices[0].device_id == "gpu-0"
    assert rocm_devices[0].name == "AMD B"
    assert rocm_devices[0].utilization_percent == 60


def test_auto_provider_probes_tools_and_uses_first_verified_device() -> None:
    commands: list[str] = []

    def find(tool: str) -> str | None:
        return f"/tools/{tool}" if tool in {"nvidia-smi", "amd-smi"} else None

    def run(command: Any, timeout: float) -> str:
        del timeout
        commands.append(Path(command[0]).name)
        return "not valid output" if "nvidia" in command[0] else AMD_OUTPUT

    collector = resolve_gpu_collector(
        "auto", command_runner=run, tool_finder=find, timeout_seconds=1
    )

    assert collector is not None
    assert commands == ["nvidia-smi", "amd-smi", "amd-smi"]
    assert collector()[0].name == "AMD A"


def test_explicit_provider_unavailable_has_clear_error() -> None:
    with pytest.raises(RuntimeError, match="provider 'nvidia'.*not installed"):
        resolve_gpu_collector("nvidia", tool_finder=lambda tool: None)


def test_auto_without_verified_tool_preserves_cpu_only_monitoring() -> None:
    assert resolve_gpu_collector("auto", tool_finder=lambda tool: None) is None


def test_gpu_command_timeout_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def timeout(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired("nvidia-smi", 3)

    monkeypatch.setattr(subprocess, "run", timeout)

    with pytest.raises(RuntimeError, match="timed out after 3 seconds"):
        run_gpu_command(["nvidia-smi"], 3)


def test_gpu_collection_is_integrated_into_resource_sampler() -> None:
    recorded = Event()
    samples: list[ResourceSample] = []

    def record(sample: ResourceSample) -> None:
        samples.append(sample)
        recorded.set()

    sampler = ResourceSampler(
        model_name="model-a",
        client_concurrency=1,
        request_rate_per_second=None,
        interval_seconds=10,
        recorder=record,
        collector=lambda: (10, 100, 10),
        gpu_collector=lambda: NvidiaSmiCollector(
            "nvidia-smi", lambda command, timeout: NVIDIA_OUTPUT
        )(),
        timestamp=lambda: datetime(2026, 1, 1, tzinfo=UTC),
    )
    sampler.start()
    assert recorded.wait(timeout=1)
    sampler.stop()

    assert [device.device_id for device in samples[0].gpu_devices] == ["0", "1"]


def benchmark_with_gpu(provider: str) -> BenchmarkSpec:
    return BenchmarkSpec.model_validate(
        {
            "name": "gpu-test",
            "models": ["model-a", "model-b"],
            "prompt_template": "Classify: {input}",
            "generation": {
                "temperature": 0,
                "max_output_tokens": 8,
                "context_length": 1024,
            },
            "execution": {
                "warmup_runs": 1,
                "repetitions": 1,
                "mode": "warm",
            },
            "resources": {
                "enabled": True,
                "sample_interval_seconds": 0.5,
                "gpu_provider": provider,
            },
            "dataset": "/tmp/cases.jsonl",
            "scorer": "classification",
        }
    )


def test_explicit_provider_fails_before_model_lifecycle() -> None:
    class NoCallsClient:
        def post(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("model lifecycle must not start")

    benchmark = benchmark_with_gpu("nvidia")
    with pytest.raises(RuntimeError, match="provider 'nvidia'"):
        execute_benchmark(
            OllamaBackend(benchmark, NoCallsClient()),
            benchmark,
            [BenchmarkCase(id="one", input="one", expected="yes")],
            gpu_tool_finder=lambda tool: None,
        )


def gpu_sample(
    cpu: float, gpu0: tuple[float, int], gpu1: tuple[float, int]
) -> ResourceSample:
    return ResourceSample(
        schema_version="1.0",
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        model_name="model-a",
        client_concurrency=1,
        system_cpu_percent=cpu,
        system_ram_used_bytes=100,
        process_rss_bytes=10,
        gpu_devices=[
            GpuDeviceSample(
                device_id="0",
                name="GPU A",
                utilization_percent=gpu0[0],
                vram_used_bytes=gpu0[1],
                vram_total_bytes=1000,
            ),
            GpuDeviceSample(
                device_id="1",
                name="GPU B",
                utilization_percent=gpu1[0],
                vram_used_bytes=gpu1[1],
                vram_total_bytes=2000,
            ),
        ],
    )


def test_per_device_aggregation_persistence_and_offline_report(tmp_path: Path) -> None:
    samples = [
        gpu_sample(10, (20, 100), (40, 200)),
        gpu_sample(20, (60, 300), (80, 600)),
    ]
    summary = aggregate_resources(samples)[0]

    assert [device.device_id for device in summary.gpu_devices] == ["0", "1"]
    assert summary.gpu_devices[0].utilization_percent.mean == 40
    assert summary.gpu_devices[0].utilization_percent.peak == 60
    assert summary.gpu_devices[1].vram_used_bytes.mean == 400
    assert summary.gpu_devices[1].vram_used_bytes.peak == 600

    store = RunPersistence.create(
        tmp_path,
        benchmark_with_gpu("none"),
        [BenchmarkCase(id="one", input="one", expected="yes")],
        "test-version",
        run_id="gpu-run",
    )
    for sample in samples:
        store.append_resource(sample)

    assert load_resource_samples(store.resources_path) == samples
    report = generate_stored_run_report(store.run_directory)
    assert report.groups[0].resource_summary is not None
    assert len(report.groups[0].resource_summary.gpu_devices) == 2
    rendered = render_benchmark_report(report)
    assert "GPU 0 (GPU A)" in rendered
    assert "GPU 1 (GPU B)" in rendered
