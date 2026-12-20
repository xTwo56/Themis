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
from themis.config import (
    BenchmarkSpec,
    LoadedSweep,
    OpenAICompatibleBackendConfig,
    load_run_config,
)
from themis.ollama import OllamaBackend, create_ollama_client
from themis.openai_compatible import OpenAICompatibleBackend, create_openai_client
from themis.persistence import (
    load_run_manifest,
    resume_persisted_benchmark,
    run_resolved_benchmark,
)
from themis.reporting import (
    export_benchmark_report,
    generate_stored_run_report,
    render_benchmark_report,
)
from themis.sweep import resume_sweep, run_sweep
from themis.sweep_manifest import SWEEP_MANIFEST
from themis.sweep_reporting import render_sweep_report, write_sweep_report
from themis.workload import load_cases


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="themis",
        description="Run and report reproducible local inference benchmarks.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="execute a benchmark or parameter sweep",
    )
    run_parser.add_argument(
        "config", type=Path, help="benchmark or parameter sweep YAML file"
    )
    run_parser.add_argument(
        "--output",
        type=Path,
        default=Path("results"),
        help="run or sweep output root (default: results)",
    )

    report_parser = subparsers.add_parser(
        "report",
        help="regenerate a report from a stored run or sweep",
    )
    report_parser.add_argument(
        "directory", type=Path, help="stored run or sweep directory"
    )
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
    resume_parser = subparsers.add_parser(
        "resume",
        help="resume an interrupted benchmark run or sweep",
    )
    resume_parser.add_argument(
        "directory", type=Path, help="interrupted run or sweep directory"
    )
    for command in (run_parser, report_parser, resume_parser):
        command.add_argument(
            "--no-diagnostics",
            dest="diagnostics",
            action="store_false",
            help="skip performance diagnostics when generating reports",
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


def _run(config_path: Path, output_root: Path, diagnostics: bool) -> Path:
    config = load_run_config(config_path)
    if isinstance(config, LoadedSweep):
        return run_sweep(
            config, output_root, _backend_session, _progress, diagnostics=diagnostics
        )

    cases = load_cases(config)
    with _backend_session(config) as backend:
        identity = backend.health_check()
        _, run_directory = run_resolved_benchmark(
            backend,
            config,
            cases,
            identity.version or "unknown",
            output_root,
        )

    report = generate_stored_run_report(run_directory, diagnostics=diagnostics)
    export_benchmark_report(report, run_directory)
    return run_directory


def _report(run_directory: Path, diagnostics: bool) -> str:
    if _is_sweep(run_directory):
        return render_sweep_report(
            write_sweep_report(run_directory, diagnostics=diagnostics)
        )
    report = generate_stored_run_report(run_directory, diagnostics=diagnostics)
    export_benchmark_report(report, run_directory)
    return render_benchmark_report(report)


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _is_sweep(run_directory: Path) -> bool:
    benchmark_manifest = run_directory / "manifest.json"
    sweep_manifest = run_directory / SWEEP_MANIFEST
    if sweep_manifest.is_file():
        if benchmark_manifest.is_file():
            raise ValueError(
                "ambiguous directory: both manifest.json and sweep.json exist"
            )
        return True
    if not benchmark_manifest.is_file():
        raise ValueError(f"expected manifest.json or sweep.json in {run_directory}")
    return False


def _resume(run_directory: Path, diagnostics: bool) -> Path:
    if _is_sweep(run_directory):
        return resume_sweep(
            run_directory, _backend_session, _progress, diagnostics=diagnostics
        )
    manifest = load_run_manifest(run_directory / "manifest.json")
    if manifest.status != "interrupted":
        raise ValueError(f"run status {manifest.status!r} is not resumable")
    with _backend_session(manifest.benchmark_spec) as backend:
        backend.health_check()
        resume_persisted_benchmark(backend, run_directory)
    report = generate_stored_run_report(run_directory, diagnostics=diagnostics)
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
            print(_run(args.config, args.output, args.diagnostics))
        elif args.command == "report":
            print(_report(args.directory, args.diagnostics))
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
            print(_resume(args.directory, args.diagnostics))
    except KeyboardInterrupt:
        if args.command in ("run", "resume"):
            _progress("Interrupted. Resume saved work with themis resume <directory>.")
            return 130
        raise
    except Exception as error:  # noqa: BLE001 - CLI boundary converts failures to exits.
        print(f"themis {args.command}: {error}", file=sys.stderr)
        return 1
    return 0
