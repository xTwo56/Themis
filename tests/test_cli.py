from pathlib import Path
from typing import Any, Self

import httpx
import pytest
import yaml

from themis import cli
from themis.persistence import load_run_manifest, load_trial_records
from themis.reporting import BenchmarkReport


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
    benchmark_path = write_benchmark(tmp_path)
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
    assert client.requests[0]["method"] == "GET"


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
