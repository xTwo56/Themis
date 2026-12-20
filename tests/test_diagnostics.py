from datetime import UTC, datetime, timedelta

import pytest

from themis.config import BenchmarkSpec
from themis.diagnostics import render_diagnostics
from themis.reporting import build_model_groups
from themis.resources import GpuDeviceSample, ResourceSample
from themis.runner import ModelMeasurement, StreamTiming, TrialRecord

START = datetime(2026, 1, 1, tzinfo=UTC)
MS = 1_000_000


def spec() -> BenchmarkSpec:
    return BenchmarkSpec.model_validate(
        {
            "name": "offline",
            "models": ["a", "b"],
            "dataset": "unused.jsonl",
            "scorer": "classification",
            "prompt_template": "{input}",
            "execution": {
                "warmup_runs": 1,
                "repetitions": 15,
                "request_rate_per_second": 1.0,
            },
            "response_mode": "streaming",
            "generation": {
                "temperature": 0,
                "context_length": 512,
                "max_output_tokens": 20,
            },
            "resources": {"enabled": True},
        }
    )


def trial(i: int, *, latency: int = 500, segment: str = "initial") -> TrialRecord:
    identity = {
        "model_name": "a",
        "case_id": "case",
        "repetition": i + 1,
        "sequence_index": i + 1,
        "execution_segment_id": segment,
        "client_concurrency": 1,
        "request_rate_per_second": 1.0,
        "scheduled_offset_ns": i * 1_000_000_000,
        "scheduling_delay_ns": 50 * MS,
    }
    offsets = [MS * n for n in (1, 11, 21, 31, 41, 51, 61, 161)]
    return TrialRecord(
        **identity,
        schema_version="1.0",
        execution_mode="warm",
        status="succeeded",
        started_at=START + timedelta(seconds=i),
        finished_at=START + timedelta(seconds=i, milliseconds=latency),
        measurement=ModelMeasurement(
            **identity,
            response_text="yes",
            raw_response={},
            is_correct=True,
            client_duration_ns=latency * MS,
            ollama_duration_ns=450 * MS,
            load_duration_ns=50 * MS,
            prompt_duration_ns=50 * MS,
            output_duration_ns=300 * MS,
            ttft_ns=MS,
            stream_timing=StreamTiming(
                chunk_arrival_offsets_ns=offsets,
                chunk_count=len(offsets),
                streaming_duration_ns=160 * MS,
                estimated_tpot_ns=None,
            ),
        ),
    )


def test_thresholds_and_evidence_for_observations() -> None:
    records = [trial(i) for i in range(5)]
    samples = [
        ResourceSample(
            schema_version="1.0",
            model_name="a",
            timestamp=r.started_at,
            request_rate_per_second=1.0,
            client_concurrency=1,
            system_cpu_percent=90,
            system_ram_used_bytes=1,
            process_rss_bytes=1,
            gpu_devices=[
                GpuDeviceSample(
                    device_id="0",
                    name="local",
                    utilization_percent=89,
                    vram_used_bytes=90,
                    vram_total_bytes=100,
                )
            ],
        )
        for r in records
    ]
    group = build_model_groups(spec(), records, samples)[0]
    checks = group.diagnostics[0].checks
    latency, scheduling, streaming, cpu, gpu, vram, degradation = checks
    assert all(
        c.status == "observed" and c.limitation
        for c in (latency, scheduling, streaming, cpu, vram)
    )
    assert latency.evidence["component"] == "decoding"
    assert latency.evidence["median_request_share"] == 0.6
    assert scheduling.evidence["median_delay_ns"] == 50 * MS
    assert scheduling.suspected_bottleneck
    assert streaming.evidence == {
        "streams": 5,
        "gaps": 35,
        "median_gap_ns": 10 * MS,
        "p95_gap_ns": 100 * MS,
    }
    assert cpu.evidence["scope"] == "benchmark_host"
    assert gpu.status == "not_observed"
    assert vram.evidence["device_id"] == "0"
    assert cpu.suspected_bottleneck is vram.suspected_bottleneck is None
    assert degradation.status == "insufficient"
    assert "Hypothesis:" in "\n".join(render_diagnostics(group.diagnostics))


@pytest.mark.parametrize(
    ("last_latency", "status"), [(750, "observed"), (749, "not_observed")]
)
def test_degradation_requires_two_later_windows(last_latency: int, status: str) -> None:
    records = [trial(i, latency=[500, 800, last_latency][i // 5]) for i in range(15)]
    group = build_model_groups(spec(), records[::-1])[0]
    check = group.diagnostics[0].checks[-1]
    assert check.rule == "sustained_degradation"
    assert check.status == status
    if status == "observed":
        assert check.evidence["baseline_median_ns"] == 500 * MS
        assert check.evidence["last_median_ns"] == 750 * MS
    split = records[:10] + [
        trial(i, latency=800, segment="resume-2") for i in range(10, 15)
    ]
    segments = build_model_groups(spec(), split)[0].diagnostics
    assert [s.execution_segment_id for s in segments] == ["initial", "resume-2"]
    assert all(s.checks[-1].status == "insufficient" for s in segments)


def test_invalid_missing_and_insufficient_measurements() -> None:
    records = [trial(i) for i in range(5)]
    records[0].measurement.prompt_duration_ns = None
    records[1].measurement.load_duration_ns = 500 * MS
    records[2].measurement.ollama_duration_ns = 600 * MS
    for record in records[2:]:
        record.measurement.stream_timing = None
    records[0].scheduling_delay_ns = records[0].measurement.scheduling_delay_ns = 0
    records[1].scheduling_delay_ns = records[1].measurement.scheduling_delay_ns = 0
    records[2].scheduling_delay_ns = records[2].measurement.scheduling_delay_ns = 0
    checks = build_model_groups(spec(), records)[0].diagnostics[0].checks
    assert checks[0].status == "insufficient"
    assert checks[0].evidence == {
        "valid_trials": 2,
        "inconsistent_trials": 2,
        "missing_trials": 1,
    }
    assert checks[1].status == "not_observed"
    assert checks[2].status == "insufficient"
    assert checks[3].status == "insufficient"
    records[0].execution_mode = "cold"
    cold = build_model_groups(spec(), records)[-1].diagnostics[0]
    assert cold.incompatible_trial_count == 1 and not cold.checks


def test_resource_samples_are_not_multiplied_by_overlap_or_resume() -> None:
    records = [trial(i) for i in range(5)]
    for r in records:
        r.started_at = START
    sample = ResourceSample(
        schema_version="1.0",
        model_name="a",
        timestamp=START,
        client_concurrency=1,
        request_rate_per_second=1.0,
        system_cpu_percent=100,
        system_ram_used_bytes=0,
        process_rss_bytes=0,
    )
    samples = [sample] * 5 + [
        sample.model_copy(
            update={
                "timestamp": START + timedelta(milliseconds=i),
                "execution_segment_id": "resume-2",
            }
        )
        for i in range(5)
    ]
    check = build_model_groups(spec(), records, samples)[0].diagnostics[0].checks[3]
    assert check.status == "insufficient"
    assert check.evidence["samples"] == 1
