import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx

from themis.config import BenchmarkSpec, load_benchmark
from themis.persistence import run_persisted_benchmark
from themis.reporting import (
    export_benchmark_report,
    generate_stored_run_report,
    render_benchmark_report,
)
from themis.runner import create_ollama_client


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="themis",
        description="Run and report reproducible Ollama benchmarks.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="execute a benchmark and persist its results",
    )
    run_parser.add_argument("benchmark", type=Path, help="benchmark YAML file")
    run_parser.add_argument(
        "--output",
        type=Path,
        default=Path("results"),
        help="run directory root (default: results)",
    )

    report_parser = subparsers.add_parser(
        "report",
        help="regenerate a report from a stored run",
    )
    report_parser.add_argument("run_directory", type=Path, help="stored run directory")
    return parser


def _ollama_version(client: httpx.Client, benchmark: BenchmarkSpec) -> str:
    try:
        response = client.get(
            benchmark.ollama_version_url,
            timeout=benchmark.request_timeout_seconds,
        )
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise RuntimeError(
            f"Ollama is unavailable at {benchmark.ollama_base_url}: {error}"
        ) from error

    document = response.json()
    if not isinstance(document, dict) or not isinstance(document.get("version"), str):
        raise TypeError("Ollama version response does not contain a string version")
    return document["version"]


def _run(benchmark_path: Path, output_root: Path) -> Path:
    benchmark = load_benchmark(benchmark_path)
    with create_ollama_client(benchmark) as client:
        ollama_version = _ollama_version(client, benchmark)
        _, run_directory = run_persisted_benchmark(
            client,
            benchmark_path,
            ollama_version,
            output_root,
        )

    report = generate_stored_run_report(run_directory)
    export_benchmark_report(report, run_directory)
    return run_directory


def _report(run_directory: Path) -> str:
    report = generate_stored_run_report(run_directory)
    export_benchmark_report(report, run_directory)
    return render_benchmark_report(report)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            print(_run(args.benchmark, args.output))
        else:
            print(_report(args.run_directory))
    except Exception as error:  # noqa: BLE001 - CLI boundary converts failures to exits.
        print(f"themis {args.command}: {error}", file=sys.stderr)
        return 1
    return 0
