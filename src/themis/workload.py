"""Resolve benchmark inputs before opening an inference session."""

from pathlib import Path
from random import Random

from themis.config import (
    BenchmarkCase,
    BenchmarkSpec,
    SyntheticWorkload,
    load_dataset,
)

_WORDS = (
    "red",
    "blue",
    "green",
    "black",
    "white",
    "gold",
    "silver",
    "brown",
    "orange",
    "yellow",
    "pink",
    "purple",
)


def generate_synthetic_cases(workload: SyntheticWorkload) -> list[BenchmarkCase]:
    """Use common words as approximate input units, never as measured token counts."""
    rng = Random(workload.seed)
    cases = []
    for index in range(workload.case_count):
        words = rng.choices(_WORDS, k=workload.target_input_tokens)
        cases.append(
            BenchmarkCase(
                id=f"synthetic-{index + 1}", input=" ".join(words), expected=words[-1]
            )
        )
    return cases


def validate_context(benchmark: BenchmarkSpec, cases: list[BenchmarkCase]) -> None:
    """Budget one token per extra prompt byte and 10% headroom for token uncertainty."""
    if benchmark.workload is None:
        return
    target = benchmark.workload.target_input_tokens
    reserve = (target + 9) // 10
    generation = benchmark.generation
    for case in cases:
        prompt = benchmark.prompt_template.format(input=case.input)
        if case.input not in prompt:
            raise ValueError("prompt formatting must preserve the full synthetic input")
        overhead = len(prompt.encode()) - len(case.input.encode())
        required = target + overhead + reserve + generation.max_output_tokens
        if required > generation.context_length:
            raise ValueError(
                f"estimated {required} tokens exceeds context_length={generation.context_length} "
                f"(input target {target}, prompt overhead {overhead}, "
                f"uncertainty reserve {reserve}, output budget {generation.max_output_tokens})"
            )


def load_cases(benchmark: BenchmarkSpec) -> list[BenchmarkCase]:
    if benchmark.dataset is not None:
        return load_dataset(Path(benchmark.dataset), benchmark.scorer)
    if benchmark.workload is None:
        raise ValueError("benchmark requires a dataset or synthetic workload")
    cases = generate_synthetic_cases(benchmark.workload)
    validate_context(benchmark, cases)
    return cases
