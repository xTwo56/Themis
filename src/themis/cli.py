import argparse
import sys
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any

from themis.backend import InferenceBackend
from themis.comparison import (
    compare_stored_runs,
    export_comparison,
    load_comparison_policy,
    render_comparison,
)
from themis.config import BenchmarkSpec, OpenAICompatibleBackendConfig, load_benchmark
from themis.ollama import OllamaBackend, create_ollama_client
from themis.openai_compatible import OpenAICompatibleBackend, create_openai_client
from themis.persistence import (
    load_run_manifest,
    resume_persisted_benchmark,
    run_persisted_benchmark,
)
from themis.reporting import (
    export_benchmark_report,
    generate_stored_run_report,
    render_benchmark_report,
)
from themis.sweep import SWEEP_MANIFEST, resume_sweep, run_sweep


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
    compare_parser = subparsers.add_parser(
        "compare",
        help="compare a candidate run with a stored baseline",
    )
    compare_parser.add_argument(
        "baseline_run", type=Path, help="baseline run directory"
    )
    compare_parser.add_argument(
        "candidate_run", type=Path, help="candidate run directory"
    )
    compare_parser.add_argument(
        "--policy",
        type=Path,
        help="optional comparison-policy YAML file",
    )
    sweep_parser = subparsers.add_parser(
        "sweep", help="execute a parameter sweep sequentially"
    )
    sweep_parser.add_argument("sweep", type=Path, help="sweep YAML file")
    sweep_parser.add_argument(
        "--output",
        type=Path,
        default=Path("results"),
        help="sweep root (default: results)",
    )
    resume_parser = subparsers.add_parser(
        "resume",
        help="resume an interrupted benchmark run or sweep",
    )
    resume_parser.add_argument(
        "run_directory", type=Path, help="run or sweep directory"
    )
    return parser


@contextmanager
def _backend_session(benchmark: BenchmarkSpec) -> Iterator[InferenceBackend]:
    client_context: AbstractContextManager[Any]
    if isinstance(benchmark.backend, OpenAICompatibleBackendConfig):
        client_context = create_openai_client(benchmark)
    else:
        client_context = create_ollama_client(benchmark)
    with client_context as client:
        if isinstance(benchmark.backend, OpenAICompatibleBackendConfig):
            yield OpenAICompatibleBackend(benchmark, client)
        else:
            yield OllamaBackend(benchmark, client)


def _run(benchmark_path: Path, output_root: Path) -> Path:
    benchmark = load_benchmark(benchmark_path)
    with _backend_session(benchmark) as backend:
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


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _resume(run_directory: Path) -> Path:
    if (run_directory / SWEEP_MANIFEST).is_file():
        return resume_sweep(run_directory, _backend_session, _progress)
    manifest = load_run_manifest(run_directory / "manifest.json")
    with _backend_session(manifest.benchmark_spec) as backend:
        backend.health_check()
        resume_persisted_benchmark(backend, run_directory)
    report = generate_stored_run_report(run_directory)
    export_benchmark_report(report, run_directory)
    return run_directory


def _compare(
    baseline_run: Path,
    candidate_run: Path,
    policy_path: Path | None,
) -> tuple[str, bool]:
    policy = load_comparison_policy(policy_path) if policy_path is not None else None
    comparison = compare_stored_runs(baseline_run, candidate_run, policy)
    export_comparison(comparison)
    return render_comparison(comparison), comparison.status == "failed"


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            print(_run(args.benchmark, args.output))
        elif args.command == "sweep":
            print(run_sweep(args.sweep, args.output, _backend_session, _progress))
        elif args.command == "report":
            print(_report(args.run_directory))
        elif args.command == "compare":
            rendered, violated = _compare(
                args.baseline_run,
                args.candidate_run,
                args.policy,
            )
            print(rendered)
            if violated:
                return 1
        else:
            print(_resume(args.run_directory))
    except KeyboardInterrupt:
        if args.command == "sweep" or (
            args.command == "resume" and (args.run_directory / SWEEP_MANIFEST).is_file()
        ):
            _progress(
                "Sweep interrupted. Continue with themis resume <sweep-directory>."
            )
            return 130
        raise
    except Exception as error:  # noqa: BLE001 - CLI boundary converts failures to exits.
        print(f"themis {args.command}: {error}", file=sys.stderr)
        return 1
    return 0
