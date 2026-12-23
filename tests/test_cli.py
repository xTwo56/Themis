from pathlib import Path
from typing import Any, Self

import httpx
import pytest
import yaml

from themis import cli, persistence, reporting, sweep, workload
from themis.config import load_sweep
from themis.persistence import load_run_manifest, load_trial_records
from themis.planning import plan_sweep
from themis.reporting import BenchmarkReport
from themis.runner import BenchmarkResult
from themis.sweep_reporting import SweepReport, generate_stored_sweep_report


class StubResponse:
    def __init__(self, document: dict[str, Any]) -> None:
        self.document = document

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self.document


class StubClient:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def get(self, url: str, *, timeout: float) -> StubResponse:
        self.requests.append({"method": "GET", "url": url, "timeout": timeout})
        return StubResponse({"version": "0.12.0"})

    def post(
        self,
        url: str,
        *,
        json: dict[str, Any],
        timeout: float,
    ) -> StubResponse:
        self.requests.append(
            {"method": "POST", "url": url, "json": json, "timeout": timeout}
        )
        if "prompt" not in json:
            return StubResponse({})
        return StubResponse(
            {
                "response": "yes",
                "total_duration": 20,
                "load_duration": 1,
                "prompt_eval_count": 3,
                "prompt_eval_duration": 10,
                "eval_count": 2,
                "eval_duration": 5,
            }
        )


def write_benchmark(tmp_path: Path) -> Path:
    dataset_path = tmp_path / "cases.jsonl"
    dataset_path.write_text(
        '{"id":"one","input":"question","expected":"yes"}\n',
        encoding="utf-8",
    )
    benchmark_path = tmp_path / "benchmark.yaml"
    benchmark_path.write_text(
        yaml.safe_dump(
            {
                "name": "cli-test",
                "models": ["model-a", "model-b"],
                "prompt_template": "Answer: {input}",
                "generation": {
                    "temperature": 0.0,
                    "max_output_tokens": 8,
                    "context_length": 2048,
                },
                "execution": {
                    "warmup_runs": 0,
                    "repetitions": 1,
                    "mode": "cold",
                },
                "dataset": dataset_path.name,
                "scorer": "classification",
            }
        ),
        encoding="utf-8",
    )
    return benchmark_path


def test_run_command_persists_complete_run_and_prints_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    benchmark_path = write_benchmark(tmp_path).rename(tmp_path / "sweep.yaml")
    output_root = tmp_path / "output"
    client = StubClient()
    monkeypatch.setattr(cli, "create_ollama_client", lambda benchmark: client)

    exit_code = cli.main(["run", str(benchmark_path), "--output", str(output_root)])

    captured = capsys.readouterr()
    run_directory = Path(captured.out.strip())
    assert exit_code == 0
    assert captured.err == ""
    assert run_directory.parent == output_root
    assert load_run_manifest(run_directory / "manifest.json").status == "completed"
    assert len(load_trial_records(run_directory / "trials.jsonl")) == 2
    assert (run_directory / "result.json").is_file()
    report = BenchmarkReport.model_validate_json(
        (run_directory / "report.json").read_text(encoding="utf-8")
    )
    assert [group.model_name for group in report.groups] == ["model-a", "model-b"]
    assert all(group.diagnostics for group in report.groups)
    assert client.requests[0]["method"] == "GET"


def test_interrupted_benchmark_resumes_from_manifest_without_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_benchmark(tmp_path)
    root = tmp_path / "output"

    class InterruptingClient(StubClient):
        def post(
            self, url: str, *, json: dict[str, Any], timeout: float
        ) -> StubResponse:
            if json["model"] == "model-b" and "prompt" in json:
                raise KeyboardInterrupt
            return super().post(url, json=json, timeout=timeout)

    monkeypatch.setattr(cli, "create_ollama_client", lambda _: InterruptingClient())
    assert cli.main(["run", str(path), "--output", str(root)]) == 130
    assert "themis resume" in capsys.readouterr().err
    (directory,) = root.iterdir()
    assert load_run_manifest(directory / "manifest.json").status == "interrupted"

    path.write_text("invalid: changed", encoding="utf-8")
    monkeypatch.setattr(cli, "create_ollama_client", lambda _: StubClient())
    assert cli.main(["resume", str(directory)]) == 0
    assert Path(capsys.readouterr().out.strip()) == directory
    assert load_run_manifest(directory / "manifest.json").status == "completed"
    assert [
        r.execution_segment_id for r in load_trial_records(directory / "trials.jsonl")
    ] == [
        "initial",
        "resume-2",
    ]
    monkeypatch.setattr(
        cli, "_backend_session", lambda _: pytest.fail("opened backend")
    )
    assert cli.main(["resume", str(directory)]) == 1
    assert "not resumable" in capsys.readouterr().err


def test_report_regenerates_and_displays_without_ollama(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    benchmark_path = write_benchmark(tmp_path)
    client = StubClient()
    monkeypatch.setattr(cli, "create_ollama_client", lambda benchmark: client)
    assert cli.main(["run", str(benchmark_path), "--output", str(tmp_path)]) == 0
    run_directory = Path(capsys.readouterr().out.strip())
    (run_directory / "report.json").unlink()
    monkeypatch.setattr(
        cli,
        "create_ollama_client",
        lambda benchmark: pytest.fail("report contacted Ollama"),
    )

    exit_code = cli.main(["report", str(run_directory)])

    output = capsys.readouterr()
    assert exit_code == 0
    assert "model-a [cold]" in output.out
    assert "2 total" not in output.out
    assert "1/1 (100.0%)" in output.out
    assert (run_directory / "report.json").is_file()


def test_invalid_configuration_returns_nonzero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    benchmark_path = tmp_path / "invalid.yaml"
    benchmark_path.write_text("name: incomplete\n", encoding="utf-8")

    assert cli.main(["run", str(benchmark_path)]) == 1
    assert "themis run:" in capsys.readouterr().err


def test_unavailable_ollama_returns_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    benchmark_path = write_benchmark(tmp_path)

    class UnavailableClient(StubClient):
        def get(self, url: str, *, timeout: float) -> StubResponse:
            request = httpx.Request("GET", url)
            raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(
        cli, "create_ollama_client", lambda benchmark: UnavailableClient()
    )

    assert cli.main(["run", str(benchmark_path)]) == 1
    assert "Ollama is unavailable" in capsys.readouterr().err


def test_failed_execution_returns_nonzero_and_retains_failed_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    benchmark_path = write_benchmark(tmp_path)
    output_root = tmp_path / "output"

    class FailingClient(StubClient):
        def post(
            self,
            url: str,
            *,
            json: dict[str, Any],
            timeout: float,
        ) -> StubResponse:
            if "prompt" in json:
                raise RuntimeError("inference failed")
            return super().post(url, json=json, timeout=timeout)

    monkeypatch.setattr(cli, "create_ollama_client", lambda benchmark: FailingClient())

    assert cli.main(["run", str(benchmark_path), "--output", str(output_root)]) == 1
    assert "inference failed" in capsys.readouterr().err
    run_directories = list(output_root.iterdir())
    assert len(run_directories) == 1
    run_directory = run_directories[0]
    assert load_run_manifest(run_directory / "manifest.json").status == "failed"
    records = load_trial_records(run_directory / "trials.jsonl")
    assert len(records) == 1
    assert records[0].status == "failed"
    assert not (run_directory / "result.json").exists()
    assert not (run_directory / "report.json").exists()


def test_malformed_stored_results_return_nonzero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_directory = tmp_path / "bad-run"
    run_directory.mkdir()
    (run_directory / "manifest.json").write_text("{}", encoding="utf-8")
    (run_directory / "trials.jsonl").write_text("{\n", encoding="utf-8")

    assert cli.main(["report", str(run_directory)]) == 1
    assert "themis report:" in capsys.readouterr().err


@pytest.mark.parametrize(
    "arguments",
    [
        ["--help"],
        ["run", "--help"],
        ["report", "--help"],
        ["compare", "--help"],
        ["resume", "--help"],
    ],
)
def test_help_exits_successfully(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(arguments)
    assert exit_info.value.code == 0


def test_missing_command_exits_with_argument_error() -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main([])
    assert exit_info.value.code == 2


def test_top_level_commands_and_removed_sweep(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert "{run,report,compare,resume}" in cli.build_parser().format_help()
    with pytest.raises(SystemExit) as error:
        cli.main(["sweep", "config.yaml"])
    assert error.value.code == 2
    assert "invalid choice: 'sweep'" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ("", "YAML mapping"),
        ("[models, parameters]", "YAML mapping"),
        ("unrelated: true", "unrecognized configuration"),
        ("models: [a, b]\nbenchmark: base.yaml\nparameters: []", "ambiguous"),
        ("name: demo\nmax_candidates: 2", "ambiguous"),
        ("benchmark: base.yaml", "parameters"),
        ("parameters: []", "benchmark"),
        ("benchmark: base.yaml\nparameters: []\nextra: 1", "extra"),
        ("models: [a, b]\nunknown: true", "unknown"),
    ],
)
def test_run_rejects_invalid_config_before_backend_or_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    document: str,
    message: str,
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(document, encoding="utf-8")
    root = tmp_path / "output"
    monkeypatch.setattr(
        cli, "_backend_session", lambda _: pytest.fail("opened backend")
    )
    assert cli.main(["run", str(config), "--output", str(root)]) == 1
    error = capsys.readouterr().err
    assert "themis run:" in error and message in error
    assert not root.exists()


def test_run_validates_dataset_before_contacting_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_benchmark(tmp_path)
    (tmp_path / "cases.jsonl").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        cli, "_backend_session", lambda _: pytest.fail("opened backend")
    )
    assert cli.main(["run", str(config)]) == 1
    assert "BenchmarkCase" in capsys.readouterr().err


@pytest.mark.parametrize("both", [True, False])
def test_resume_requires_exactly_one_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    both: bool,
) -> None:
    if both:
        for name in ("manifest.json", "sweep.json"):
            (tmp_path / name).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        cli, "_backend_session", lambda _: pytest.fail("opened backend")
    )
    assert cli.main(["resume", str(tmp_path)]) == 1
    error = capsys.readouterr().err
    assert "manifest.json" in error and "sweep.json" in error
    assert ("ambiguous" if both else "expected") in error


def write_sweep(root: Path) -> Path:
    base = write_benchmark(root)
    document = yaml.safe_load(base.read_text())
    document["execution"] = {"mode": "warm", "warmup_runs": 1, "repetitions": 2}
    base.write_text(yaml.safe_dump(document))
    path = root / "sweep.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "benchmark": base.name,
                "parameters": [
                    {"name": "model", "values": ["second", "first"]},
                    {"name": "temperature", "values": [0.5, 0]},
                ],
            }
        )
    )
    return path


def read_sweep(directory: Path) -> sweep.SweepManifest:
    return sweep.SweepManifest.model_validate_json(
        (directory / "sweep.json").read_bytes()
    )


def read_sweep_report(directory: Path) -> SweepReport:
    return SweepReport.model_validate_json((directory / "report.json").read_bytes())


@pytest.mark.parametrize("sweeping", [False, True])
def test_diagnostics_are_optional_and_regenerate_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sweeping: bool,
) -> None:
    config = write_sweep(tmp_path) if sweeping else write_benchmark(tmp_path)
    root = tmp_path / "out"

    def groups(directory: Path):
        if sweeping:
            return [
                g for c in read_sweep_report(directory).candidates for g in c.groups
            ]
        return BenchmarkReport.model_validate_json(
            (directory / "report.json").read_bytes()
        ).groups

    class Interrupted(StubClient):
        def post(
            self, url: str, *, json: dict[str, Any], timeout: float
        ) -> StubResponse:
            if len(self.requests) == 3:
                raise KeyboardInterrupt
            return super().post(url, json=json, timeout=timeout)

    with monkeypatch.context() as patch:
        patch.setattr(
            reporting, "evaluate_diagnostics", lambda *_: pytest.fail("diagnostics ran")
        )
        patch.setattr(cli, "create_ollama_client", lambda _: Interrupted())
        command = ["run", str(config), "--output", str(root), "--no-diagnostics"]
        assert cli.main(command) == 130
        (directory,) = root.iterdir()
        patch.setattr(cli, "create_ollama_client", lambda _: StubClient())
        assert cli.main(["resume", str(directory), "--no-diagnostics"]) == 0
        assert cli.main(command) == 0
        for run in root.iterdir():
            assert all(g.diagnostics is None for g in groups(run))
            assert cli.main(["report", str(run), "--no-diagnostics"]) == 0
            if sweeping:
                for child in read_sweep(run).candidates:
                    assert (
                        '"diagnostics"'
                        not in (run / child.run_id / "report.json").read_text()
                    )
        assert "Diagnostics" not in capsys.readouterr().out

    before = [g.model_dump() for g in groups(directory)]
    monkeypatch.setattr(
        cli, "_backend_session", lambda _: pytest.fail("opened backend")
    )
    assert cli.main(["report", str(directory)]) == 0
    assert "Diagnostics" in capsys.readouterr().out
    after = groups(directory)
    assert all(g.diagnostics for g in after)
    assert [g.model_dump(exclude={"diagnostics"}) for g in after] == before
    assert cli.main(["report", str(directory)]) == 0
    assert groups(directory) == after


def test_bursty_sweep_preserves_periods_in_offline_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_sweep(tmp_path)
    base = tmp_path / "benchmark.yaml"
    config = yaml.safe_load(base.read_text())
    config["execution"].update(
        arrival_distribution="bursty",
        arrival_seed=0,
        burst={
            "base_rate_per_second": 1_000_000,
            "burst_rate_per_second": 4_000_000,
            "base_duration_seconds": 0.000001,
            "burst_duration_seconds": 0.0000005,
        },
    )
    base.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(cli, "create_ollama_client", lambda _: StubClient())
    assert cli.main(["run", str(path), "--output", str(tmp_path)]) == 0
    directory = Path(capsys.readouterr().out.strip())
    report = read_sweep_report(directory)
    for candidate in report.candidates:
        group = candidate.groups[0]
        assert group.offered_requests_per_second == 2_000_000
        assert group.traffic_periods.base.total_trial_count == 1
        assert group.traffic_periods.burst.total_trial_count == 1
    monkeypatch.setattr(
        cli, "_backend_session", lambda _: pytest.fail("backend opened")
    )
    assert cli.main(["report", str(directory)]) == 0
    assert "burst: 1 trials" in capsys.readouterr().out
    assert read_sweep_report(directory) == report


def test_sweep_cli_sequential_lifecycle_and_independent_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_sweep(tmp_path).rename(tmp_path / "ordinary-benchmark.yaml")
    plan = plan_sweep(load_sweep(path))
    root = tmp_path / "results"
    client = StubClient()
    monkeypatch.setattr(cli, "create_ollama_client", lambda _: client)
    checkpoints = []
    write = sweep.atomic_write_text

    def checkpoint(path: Path, content: str) -> None:
        write(path, content)
        checkpoints.append(read_sweep(path.parent))

    monkeypatch.setattr(sweep, "atomic_write_text", checkpoint)
    assert cli.main(["run", str(path), "--output", str(root)]) == 0
    output = capsys.readouterr()
    directory = Path(output.out.strip())
    assert directory.parent == root
    assert "[1/4]" in output.err and "[4/4]" in output.err
    assert [c.status for c in checkpoints[0].candidates] == ["pending"] * 4
    assert all(
        sum(c.status == "running" for c in m.candidates) <= 1 for m in checkpoints
    )
    manifest = read_sweep(directory)
    assert manifest.status == "completed"
    aggregate = read_sweep_report(directory)
    assert aggregate.sweep_id == manifest.sweep_id
    assert aggregate.status == "completed"
    assert len(aggregate.candidates) == len(plan.candidates)
    assert len({c.run_id for c in manifest.candidates}) == 4
    requests = [
        request["json"] for request in client.requests if request["method"] == "POST"
    ]
    for index, (candidate, planned) in enumerate(
        zip(manifest.candidates, plan.candidates, strict=True)
    ):
        assert candidate.candidate_id == planned.candidate_id
        assert candidate.benchmark == planned.benchmark
        assert candidate.status == "completed"
        calls = requests[index * 5 : (index + 1) * 5]
        assert [call["keep_alive"] for call in calls] == [0, -1, -1, -1, 0]
        assert all(call["model"] == planned.parameters["model"] for call in calls)
        assert all(
            call["options"]["temperature"] == planned.parameters["temperature"]
            for call in calls[1:-1]
        )
        run = directory / candidate.run_id
        child = load_run_manifest(run / "manifest.json")
        assert child.run_id == candidate.run_id
        assert child.status == "completed"
        records = load_trial_records(run / "trials.jsonl")
        assert [r.sequence_index for r in records] == [1, 2]
        result = BenchmarkResult.model_validate_json((run / "result.json").read_bytes())
        assert result.benchmark_spec == planned.benchmark
        assert all(
            m.is_correct and m.client_duration_ns > 0 for m in result.measurements
        )
        report = BenchmarkReport.model_validate_json((run / "report.json").read_bytes())
        assert report.run_id == candidate.run_id
        assert report.groups[0].total_trial_count == 2
        summary = aggregate.candidates[index]
        assert summary.candidate_id == planned.candidate_id
        assert summary.parameters == planned.parameters
        assert summary.run_id == candidate.run_id
        assert summary.status == "completed"
        assert summary.groups == report.groups
        assert summary.groups[0].ttft_ns is None
    assert cli.main(["resume", str(directory)]) == 1
    assert "not resumable" in capsys.readouterr().err


def test_sweep_report_offline_regeneration_is_deterministic_and_read_only_for_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_sweep(tmp_path)
    root = tmp_path / "results"
    monkeypatch.setattr(cli, "create_ollama_client", lambda _: StubClient())
    assert cli.main(["run", str(config), "--output", str(root)]) == 0
    directory = Path(capsys.readouterr().out.strip())
    report = directory / "report.json"
    original = report.read_bytes()
    candidate = read_sweep(directory).candidates[0]
    child = directory / candidate.run_id
    (child / "report.json").write_text("stale report")
    (tmp_path / "cases.jsonl").write_text("invalid dataset")
    config.write_text("invalid: changed")
    before = {p: p.read_bytes() for p in directory.glob("*/*") if p.is_file()}
    monkeypatch.setattr(
        cli, "_backend_session", lambda _: pytest.fail("opened backend")
    )
    report.write_text("stale aggregate")
    replacements = []
    replace = persistence.os.replace

    def track_replace(source: Path, destination: Path) -> None:
        assert source.parent == directory and source != report
        replacements.append(destination)
        replace(source, destination)

    monkeypatch.setattr(persistence.os, "replace", track_replace)
    assert cli.main(["report", str(directory)]) == 0
    assert replacements == [report]
    output = capsys.readouterr().out
    assert candidate.candidate_id in output and "temperature=0.5" in output
    assert "second [warm]" in output and "TTFT median/p95 (ms)=n/a" in output
    assert report.read_bytes() == original
    assert generate_stored_sweep_report(directory) == read_sweep_report(directory)
    assert {p: p.read_bytes() for p in before} == before

    (child / "trials.jsonl").write_text("{")
    assert cli.main(["report", str(directory)]) == 1
    assert "line 1" in capsys.readouterr().err
    assert report.read_bytes() == original
    assert replacements == [report]


def test_sweep_setup_failure_reports_unmeasured_phases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_sweep(tmp_path)
    root = tmp_path / "results"

    def unavailable(_: object) -> None:
        raise RuntimeError("backend unavailable")

    monkeypatch.setattr(cli, "create_ollama_client", unavailable)
    assert cli.main(["run", str(config), "--output", str(root)]) == 1
    assert "backend unavailable" in capsys.readouterr().err
    (directory,) = root.iterdir()
    report = read_sweep_report(directory)
    assert report.status == "failed"
    first, *remaining = report.candidates
    assert first.status == "failed" and not (directory / first.run_id).exists()
    assert all(c.status == "pending" for c in remaining)
    assert cli.main(["report", str(directory)]) == 0
    assert "failure rate=n/a" in capsys.readouterr().out
    assert read_sweep_report(directory) == report


@pytest.mark.parametrize("synthetic", [False, True])
def test_sweep_interruption_resumes_partial_run_then_pending_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, synthetic: bool
) -> None:
    path = write_sweep(tmp_path)
    if synthetic:
        base = tmp_path / "benchmark.yaml"
        document = yaml.safe_load(base.read_text())
        del document["dataset"]
        document["prompt_template"] = "Last word: {input}"
        document["workload"] = {"type": "synthetic", "target_input_tokens": 10}
        base.write_text(yaml.safe_dump(document))
        path.write_text(
            "benchmark: benchmark.yaml\nparameters:\n"
            "  - {name: model, values: [only]}\n"
            "  - {name: workload.target_input_tokens, values: [10, 20]}\n"
            "  - {name: generation.max_output_tokens, values: [2, 3]}\n"
        )
    root = tmp_path / "results"

    class InterruptingClient(StubClient):
        prompts = 0

        def post(
            self, url: str, *, json: dict[str, Any], timeout: float
        ) -> StubResponse:
            if "prompt" in json:
                self.prompts += 1
                if self.prompts in (6, 8):
                    raise KeyboardInterrupt
            return super().post(url, json=json, timeout=timeout)

    client = InterruptingClient()
    monkeypatch.setattr(cli, "create_ollama_client", lambda _: client)
    assert cli.main(["run", str(path), "--output", str(root)]) == 130
    (directory,) = root.iterdir()
    interrupted = read_sweep(directory)
    assert interrupted.status == "interrupted"
    assert [c.status for c in interrupted.candidates] == [
        "completed",
        "interrupted",
        "pending",
        "pending",
    ]
    runs = [directory / c.run_id for c in interrupted.candidates]
    original = {p: p.read_bytes() for p in runs[0].iterdir()}
    partial = runs[1] / "trials.jsonl"
    assert len(load_trial_records(partial)) == 1
    assert not runs[2].exists()
    snapshot = read_sweep_report(directory)
    assert snapshot.status == "interrupted"
    assert [c.status for c in snapshot.candidates] == [
        c.status for c in interrupted.candidates
    ]
    assert [c.groups[0].total_trial_count for c in snapshot.candidates] == [2, 1, 0, 0]
    path.write_text("invalid: changed")
    monkeypatch.setattr(
        workload,
        "generate_synthetic_cases",
        lambda _: pytest.fail("regenerated inputs"),
    )
    assert cli.main(["resume", str(directory)]) == 130
    assert read_sweep(directory).status == "interrupted"
    assert len(load_trial_records(partial)) == 1
    client.requests.clear()
    assert cli.main(["resume", str(directory)]) == 0
    completed = read_sweep(directory)
    assert completed.status == "completed"
    assert [directory / c.run_id for c in completed.candidates] == runs
    assert all(c.status == "completed" for c in completed.candidates)
    assert {p: p.read_bytes() for p in runs[0].iterdir()} == original
    assert [r.execution_segment_id for r in load_trial_records(partial)] == [
        "initial",
        "resume-3",
    ]
    assert sum(r["method"] == "GET" for r in client.requests) == 3
    # Eight prompts before the last resume, three fresh warm-ups, five missing trials.
    assert client.prompts == 16
    assert all((run / "report.json").is_file() for run in runs)
    resumed = read_sweep_report(directory)
    assert resumed.status == "completed"
    assert all(c.groups[0].total_trial_count == 2 for c in resumed.candidates)
    assert resumed.candidates[0] == snapshot.candidates[0]
    if synthetic:
        assert len(completed.dataset) == 2
        for candidate, summary in zip(
            completed.candidates, resumed.candidates, strict=True
        ):
            child = load_run_manifest(directory / candidate.run_id / "manifest.json")
            assert child.dataset == completed.dataset_for(candidate)
            assert summary.target_input_tokens == len(
                child.dataset.root[0].input.split()
            )
            assert (
                summary.max_output_tokens
                == child.benchmark_spec.generation.max_output_tokens
            )
            group = summary.groups[0]
            assert group.prompt_token_count.mean == 3
            assert group.output_token_count.median == 2
            assert group.below_budget_sequence_indices == (
                [1, 2] if summary.max_output_tokens == 3 else []
            )
        monkeypatch.setattr(
            cli, "_backend_session", lambda _: pytest.fail("backend opened")
        )
        assert cli.main(["report", str(directory)]) == 0
        assert read_sweep_report(directory) == resumed
        completed.dataset_for(completed.candidates[0]).root[0].input = "changed"
        (directory / "sweep.json").write_text(completed.model_dump_json())
        with pytest.raises(ValueError, match="fingerprint mismatch"):
            generate_stored_sweep_report(directory)


def test_sweep_resume_after_child_completion_does_not_rerun_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_sweep(tmp_path)
    root = tmp_path / "results"
    client = StubClient()
    monkeypatch.setattr(cli, "create_ollama_client", lambda _: client)

    def interrupt(*args: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(sweep, "export_benchmark_report", interrupt)
        assert cli.main(["run", str(path), "--output", str(root)]) == 130
    (directory,) = root.iterdir()
    first = directory / read_sweep(directory).candidates[0].run_id
    assert (first / "result.json").exists()
    assert not (first / "report.json").exists()
    assert cli.main(["resume", str(directory)]) == 0
    assert (first / "report.json").is_file()
    assert sum(r["method"] == "GET" for r in client.requests) == 4


def test_sweep_invalid_plan_rejected_before_backend_or_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_sweep(tmp_path)
    root = tmp_path / "results"
    path.write_text(path.read_text() + "max_candidates: 3\n")
    monkeypatch.setattr(
        cli, "create_ollama_client", lambda _: pytest.fail("backend opened")
    )
    assert cli.main(["run", str(path), "--output", str(root)]) == 1
    assert "4 candidates" in capsys.readouterr().err
    assert not root.exists()


def test_sweep_failure_is_terminal_and_retains_failed_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_sweep(tmp_path)
    root = tmp_path / "results"

    class FailingClient(StubClient):
        prompts = 0

        def post(
            self, url: str, *, json: dict[str, Any], timeout: float
        ) -> StubResponse:
            self.prompts += int("prompt" in json)
            if self.prompts == 5 and "prompt" in json:
                raise RuntimeError("generation failed")
            return super().post(url, json=json, timeout=timeout)

    client = FailingClient()
    monkeypatch.setattr(cli, "create_ollama_client", lambda _: client)
    assert cli.main(["run", str(path), "--output", str(root)]) == 1
    (directory,) = root.iterdir()
    manifest = read_sweep(directory)
    assert manifest.status == "failed"
    assert [c.status for c in manifest.candidates] == [
        "completed",
        "failed",
        "pending",
        "pending",
    ]
    assert (directory / manifest.candidates[0].run_id / "result.json").exists()
    failed = directory / manifest.candidates[1].run_id
    assert load_trial_records(failed / "trials.jsonl")[0].status == "failed"
    report = read_sweep_report(directory)
    assert report.status == "failed"
    assert [c.status for c in report.candidates] == [
        c.status for c in manifest.candidates
    ]
    failure = report.candidates[1].groups[0]
    assert failure.failed_trial_count == 1 and failure.failure_rate == 1
    assert failure.scoring is None and failure.client_duration_ns is None
    pending = report.candidates[2].groups[0]
    assert pending.model_name == "first"
    assert pending.total_trial_count == 0 and pending.failure_rate is None
    assert pending.output_token_count is None
    assert pending.below_budget_sequence_indices is None
    assert (
        pending.resource_summary is None
        and pending.achieved_requests_per_second is None
    )
    assert cli.main(["resume", str(directory)]) == 1
    assert sum(r["method"] == "GET" for r in client.requests) == 2


def test_resume_validates_even_pending_candidates_before_opening_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_sweep(tmp_path)
    root = tmp_path / "results"

    def interrupt(_: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "create_ollama_client", interrupt)
    assert cli.main(["run", str(path), "--output", str(root)]) == 130
    (directory,) = root.iterdir()
    manifest = read_sweep(directory)
    manifest.candidates[-1].benchmark.generation.temperature = 0.9
    (directory / "sweep.json").write_text(manifest.model_dump_json())
    monkeypatch.setattr(
        cli, "create_ollama_client", lambda _: pytest.fail("backend opened")
    )
    assert cli.main(["resume", str(directory)]) == 1
    assert "does not match candidate ID" in capsys.readouterr().err


def test_selection_persists_without_changing_requests_or_candidate_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = write_sweep(tmp_path)
    original = plan_sweep(load_sweep(path))
    document = yaml.safe_load(path.read_text())
    document["selection"] = {
        "constraints": {"max_failure_rate": 0},
        "objectives": [{"metric": "pass_rate", "direction": "maximize"}],
    }
    path.write_text(yaml.safe_dump(document))
    client = StubClient()
    monkeypatch.setattr(cli, "create_ollama_client", lambda _: client)
    assert cli.main(["run", str(path), "--output", str(tmp_path)]) == 0
    directory = Path(capsys.readouterr().out.strip())
    manifest = read_sweep(directory)
    assert manifest.selection.constraints.max_failure_rate == 0
    assert [c.candidate_id for c in manifest.candidates] == [
        c.candidate_id for c in original.candidates
    ]
    assert sum(r["method"] == "POST" for r in client.requests) == 5 * len(
        original.candidates
    )
    report = read_sweep_report(directory)
    assert all(c.feasibility.status == "feasible" for c in report.candidates)
    assert {p.comparison_group for p in report.pareto.points} == {1}
    assert all(p.status == "non_dominated" for p in report.pareto.points)
    monkeypatch.setattr(
        cli, "_backend_session", lambda _: pytest.fail("backend opened")
    )
    path.write_text("invalid: changed")
    assert cli.main(["report", str(directory)]) == 0
    assert capsys.readouterr().out.count("Feasibility: feasible") == len(
        original.candidates
    )
    assert read_sweep_report(directory) == report
