import argparse
import sys
from collections.abc import Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from themis.backend import InferenceBackend
from themis.config import OpenAICompatibleBackendConfig, load_benchmark
from themis.ollama import OllamaBackend, create_ollama_client
from themis.openai_compatible import OpenAICompatibleBackend, create_openai_client
from themis.persistence import run_persisted_benchmark
from themis.reporting import (
    export_benchmark_report,
    generate_stored_run_report,
    render_benchmark_report,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="themis",
        description="Run and report reproducible local inference benchmarks.",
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


def _run(benchmark_path: Path, output_root: Path) -> Path:
    benchmark = load_benchmark(benchmark_path)
    client_context: AbstractContextManager[Any]
    if isinstance(benchmark.backend, OpenAICompatibleBackendConfig):
        client_context = create_openai_client(benchmark)
    else:
        client_context = create_ollama_client(benchmark)
    with client_context as client:
        backend: InferenceBackend
        if isinstance(benchmark.backend, OpenAICompatibleBackendConfig):
            backend = OpenAICompatibleBackend(benchmark, client)
        else:
            backend = OllamaBackend(benchmark, client)
        identity = backend.health_check()
        _, run_directory = run_persisted_benchmark(
            backend,
            benchmark_path,
            identity.version or "unknown",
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
