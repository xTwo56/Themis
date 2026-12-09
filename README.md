# Themis

Themis runs deterministic classification benchmarks against local Ollama models,
persists each measured trial as it completes, and produces reproducible quality and
performance reports.

## Installation

The project uses Python 3.12 and [uv](https://docs.astral.sh/uv/):

```console
uv sync
uv run themis --help
```

Ollama must be installed and serving the models named by the benchmark when using
`themis run`. Reporting an existing run is fully offline.

## Benchmark configuration

```yaml
name: sentiment-v1
ollama_base_url: http://127.0.0.1:11434
request_timeout_seconds: 60
models: [qwen2.5:0.5b, llama3.2:1b]
prompt_template: "Classify as positive or negative: {input}"
generation:
  temperature: 0
  max_output_tokens: 8
  context_length: 4096
execution:
  mode: warm
  warmup_runs: 1
  repetitions: 3
dataset: ../datasets/sentiment.jsonl
scorer: classification
```

The dataset is JSON Lines with strict `id`, `input`, and `expected` fields. Relative
dataset paths are resolved from the benchmark YAML. The prompt must contain exactly
one `{input}` field. Model order, dataset order, and repetition order are preserved.

In `cold` mode, `warmup_runs` must be zero. The model is unloaded before each
measured request, and that request uses `keep_alive: 0`, so model loading is measured.
In `warm` mode, at least one warm-up is required. The model is unloaded first,
warmed with the first case, retained for all measured requests, then unloaded.
Warm-ups and lifecycle calls are never trial records.

## Commands

Run a benchmark and print its newly created run directory:

```console
uv run themis run bench/sentiment.yaml --output results
```

Regenerate `report.json` and display its comparison without contacting Ollama:

```console
uv run themis report results/<run-id>
```

`python -m themis` supports the same commands. Invalid configuration, Ollama
connection errors, execution failures, and malformed stored data produce a message
on standard error and a nonzero exit code.

## Metrics and result files

Each run directory contains:

- `manifest.json`: configuration, dataset, environment, Ollama version, and run state;
- `trials.jsonl`: one synchronized record per measured success or failure;
- `result.json`: raw measurements and existing quality/performance summaries after a
  successful run;
- `report.json`: report regenerated from only the manifest and trial records.

Reports group by model and execution mode. They include trial counts, exact-match
classification accuracy, and latency/duration sample count, mean, median, range,
p50, and nearest-rank p95. Prompt and output throughput are token-weighted as total
tokens divided by total valid duration; unavailable values remain undefined.
