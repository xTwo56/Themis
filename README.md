<h1 align="center">Themis</h1>

Themis is a local LLM benchmarking tool for comparing Ollama models under reproducible workloads. It runs validated datasets in deterministic order, measures inference performance and classification accuracy, and stores every trial for offline reporting.

## Contents

- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Benchmark configuration](#benchmark-configuration)
- [Dataset format](#dataset-format)
- [Execution modes](#execution-modes)
- [Metrics](#metrics)
- [Result files](#result-files)
- [Development](#development)
- [Current scope](#current-scope)

## Features

- Validated YAML benchmark specifications and JSONL datasets
- Sequential multi-model execution with controlled cold and warm runs
- Buffered and streaming inference with time-to-first-token measurement
- Latency, model-load time, token throughput, and exact-match accuracy
- Durable per-trial storage and reports for completed or interrupted runs
- `themis run`, `themis report`, `themis compare`, and `themis resume`

## Prerequisites

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally or at a configured URL
- At least two Ollama models referenced by the benchmark

A GPU is optional. Ollama can run models on supported CPUs or accelerators.

## Installation

```bash
git clone https://github.com/xTwo56/Themis.git
cd Themis
uv sync --frozen
```

Start Ollama and download the example models:

```bash
ollama serve
ollama pull qwen2.5:0.5b
ollama pull llama3.2:1b
```

Verify the CLI:

```bash
uv run --frozen themis --help
```

## Usage

Use `themis run <config.yaml>` for both benchmarks and parameter sweeps.
Themis selects the schema from the top-level YAML fields, not the filename.
Benchmark fields such as `models` and `dataset` cannot be mixed with sweep
fields such as `benchmark` and `parameters`. Both formats are validated
before execution. The optional `--output` directory defaults to `results`.

Run the included benchmark:

```bash
uv run --frozen themis run bench/sentiment.yaml --output results
```

The command prints the generated run directory. Regenerate its report without contacting Ollama:

```bash
uv run --frozen themis report results/<run-id>
```

The CLI can also be invoked with:

```bash
uv run --frozen python -m themis
```

### Parameter sweeps

Save this as `sweep.yaml` in the repository root:

```yaml
benchmark: bench/sentiment.yaml
max_candidates: 1000
parameters:
  - name: model
    values: ["qwen2.5:0.5b", "llama3.2:1b"]
  - name: temperature
    values: [0, 0.5]
```

```bash
uv run --frozen themis run sweep.yaml --output results
```

Themis validates the whole plan first, then runs one candidate at a time
with the last parameter varying fastest. Other supported parameters are
`context_length`, `max_output_tokens`, `client_concurrency` and
`request_rate_per_second`. The base benchmark must not specify
`client_concurrency_levels`.

Progress goes to stderr. The sweep directory contains `sweep.json` with the
dataset, resolved configurations, statuses and child run IDs. Each run ID
names a separate benchmark directory inside the sweep directory.

The sweep's `report.json` lists candidates in plan order, including their
parameters, statuses, and per-model execution phases. Scores, latency and
TTFT percentiles, throughput, failure rates, and resource summaries are
computed independently for each phase of each candidate. Unavailable
measurements are `null`. Regenerate the report offline from the sweep
manifest and child records, including after an interruption or failure:

```bash
uv run --frozen themis report results/<sweep-id>
```

### Configuration feasibility

Add an optional `selection` block to the sweep YAML. This example checks
request latency, successful throughput, scorer pass rate and failure rate.

```yaml
selection:
  constraints:
    max_p95_request_latency_ms: 1500
    min_successful_rps: 4
    min_pass_rate: 0.95
    max_failure_rate: 0.01
```

Configure one or more limits. All comparisons include equality. Use finite
numbers in the units specified by each key. Time, throughput and memory
limits must be positive. Pass and failure rates range from 0 to 1.

| Constraint | Measurement and prerequisites |
| --- | --- |
| `max_p95_request_latency_ms` | Client request duration in milliseconds |
| `max_p95_scheduled_to_completion_ms` | Scheduling delay plus client duration, requires scheduled traffic |
| `max_p95_ttft_ms`, `max_p95_estimated_tpot_ms` | Time to first token and estimated time per output token, require streaming |
| `min_successful_rps` | Successful requests per measured wall second, including drain |
| `min_goodput_rps` | Qualifying requests per measured wall second, requires `objectives.request` in the base benchmark |
| `min_pass_rate` | Fraction of successful responses that passed the configured scorer |
| `max_failure_rate` | Fraction of measured requests that failed |
| `max_peak_host_ram_mib` | Highest sampled system RAM use on the benchmark host |
| `max_peak_device_vram_mib` | Largest sampled VRAM use on any one observed GPU on the benchmark host |

Memory checks require `resources.enabled: true`. VRAM also requires a
`gpu_provider` of `auto`, `nvidia` or `amd`. One MiB is 1,048,576 bytes.
The report labels these measurements `benchmark_host` and identifies the
peak GPU. They include other processes running during the phase and cannot
establish how much memory the model or inference server consumed.

Each completed candidate is **feasible** when every configured check passes
for every model phase. A known violation makes it **infeasible** even if
another measurement is unavailable. Otherwise missing evidence makes it
**indeterminate**. A p95 needs timing data for every successful request.
Missing GPU readings and unavailable goodput remain null. Pending, running,
interrupted and failed candidates are indeterminate regardless of partial data.

The sweep stores the constraints in `sweep.json`. Run `themis report
<sweep-directory>` to regenerate each candidate's `feasibility` and
`by_model` checks offline, including with `--no-diagnostics`. Only explicit
selection constraints affect feasibility. Capacity and saturation retain
their own evidence rules. Selection preserves candidate order and IDs.

### Pareto frontiers

To compare feasible configurations, add an ordered list of objectives to
the sweep's `selection` block. For example, this sweep compares latency
and successful throughput among configurations with at most 1% failures.

```yaml
selection:
  constraints:
    max_failure_rate: 0.01
  objectives:
    - metric: p95_request_latency_ms
      direction: minimize
    - metric: successful_rps
      direction: maximize
```

Use the feasibility metric names without the `min_` or `max_` prefix.
The same units and prerequisites apply. Each metric can appear once and
requires an explicit `minimize` or `maximize` direction. List order only
controls display. For example, `goodput_rps` requires request objectives,
and `peak_host_ram_mib` and `peak_device_vram_mib` retain benchmark-host
scope.

Themis compares completed, feasible candidates with finite observations
for every objective in every model phase. Comparison groups hold the
dataset, prompt, workload shape, output budget, scoring, execution and
arrival schedule, concurrency, backend and other measurement settings
fixed. Temperature, context length and an explicitly swept model can vary.
The recorded OS, platform, Python and backend versions and observed GPU
inventory must match. These records cannot verify identical physical
hardware or background activity.

A candidate dominates another when it is at least as good on every
objective and strictly better on at least one. For multi-model candidates
the rule applies across all matching phases without averaging. Tied
configurations retain their own IDs. The non-dominated candidates in each
group form its frontier, including a lone eligible candidate.

The `pareto.points` list in `report.json` preserves plan order. It includes
comparison group numbers, per-model values and exclusion reasons. Each
dominated point identifies the first dominating candidate in plan order
and the metrics on which it was strictly better. Comparisons use observed
values at stored precision and make no claim of statistical significance.
Regenerate offline with `themis report <sweep-directory>`, including with
`--no-diagnostics`. Omit `selection.objectives` to skip frontier analysis.

### Offline saturation analysis

Sweep reports compare adjacent loads in increasing order. Sweep
`request_rate_per_second` at fixed `client_concurrency`, or sweep
`client_concurrency` without a request rate for closed-loop analysis. If
both vary, each concurrency gets its own rate curve. The report separates
models, backend settings, datasets, workload shapes, generation options,
objectives, arrival distributions and other non-load settings. Candidate
summaries retain plan order. Each point in `report.json` links back by
candidate ID. Regenerate with `themis report <sweep-directory>`.
Use `--no-diagnostics` to skip this analysis.

The following rules apply to each adjacent pair.

- Require two completed loads at least 20% apart, each with positive measured
  wall time and at least 20 successful requests with complete timing. Rate
  sweeps also require an increase in realized scheduled RPS. This measures
  the arrival schedule, which can differ from actual client dispatch.
- Divide successful requests by measured group wall seconds, including
  drain and failed requests' time and excluding gaps between execution
  segments. The existing achieved RPS includes failed requests in its count.
- Flag **potential saturation** when successful RPS stays within ±10% of
  the lower load's value and nearest-rank p95 rises by at least 25%.
  Rate sweeps use each successful request's scheduling delay plus client
  duration before computing p95. Closed-loop sweeps use client duration.
  A larger throughput drop falls outside this plateau rule.
- Report insufficient evidence for unusable intervals. Incomplete candidates,
  bursty workloads, unresolved wall times and short samples cannot contribute
  to a finding. The analysis never bridges a missing or excluded load.
  A curve needs one evaluable pair to report an observation or its absence.

At the higher rate, scheduling delay p95 of at least 20% of scheduled-to-
completion p95, or request p95 growth below 25%, suggests dispatch pressure.
If peak in-flight requests also reach the configured cap, the report flags a
possible client concurrency constraint. Otherwise it flags dispatch. The
remaining findings, including closed-loop plateaus, are consistent with
possible inference-server saturation. Client timings alone cannot establish
the cause. These p95 comparisons are heuristic, and failures can change the
mix of successful requests. Failure rate, realized scheduled RPS, scheduling
delays and configured goodput provide context. Missing goodput stays
unavailable. No interval establishes a capacity limit.

### Workload capacity estimates

Add aggregate service-level objectives (SLOs) to the sweep's base benchmark.
For example, a rate sweep can require low failure rates, timely responses and
at least four correct responses per second.

```yaml
objectives:
  aggregate:
    max_failure_rate: 0.01
    max_p95_scheduled_to_completion_ms: 1500
    min_goodput_rps: 4
  request:
    require_correct: true
```

All aggregate limits are optional and inclusive. Configure at least one to
enable verification. Without aggregate objectives the report gives no
capacity estimate. The available limits are as follows.

| Limit | Evidence |
| --- | --- |
| `max_p95_request_latency_ms` | Client request duration |
| `max_p95_scheduled_to_completion_ms` | Scheduling delay plus request duration, for scheduled traffic |
| `max_p95_ttft_ms`, `max_p95_estimated_tpot_ms` | Recorded streaming timings |
| `max_failure_rate` | Failed requests divided by all measured trials |
| `min_pass_rate` | Scorer passes divided by successful requests |
| `min_goodput_rps` | Qualifying requests per measured second, requires `objectives.request` |

Use finite positive limits for milliseconds and goodput. Failure and pass
rates are fractions from 0 to 1. Each configured p95 requires observations
for every successful request. A known violation fails the load. Otherwise,
missing required evidence leaves the outcome unavailable.

Capacity uses the same independent groups and per-load eligibility checks
as saturation analysis, including **20 successful requests** per completed
load. It needs neither a plateau nor a minimum load step. The report lists
the highest tested load meeting all aggregate SLOs and the highest verified
pass. A rate-controlled pass additionally requires **successful RPS divided
by realized scheduled RPS ≥ 95%**. The denominator uses recorded arrival
offsets within execution segments. An absent rate leaves attainment unknown.
Closed-loop loads are measured in concurrent clients and skip this check.

The next failing load is the lowest known failure above the highest verified
pass. A **provisional estimate** equals that passing load only when a higher
failure bounds it, every point is evaluable and no failure precedes a later
pass. Single loads, unavailable points and non-monotonic outcomes retain
their individual results without a capacity estimate. All-pass sweeps leave
the upper bound unobserved. All-fail sweeps have no verified pass.

For example, passes at 5 and 10 RPS followed by a failure at 15 RPS yield a
provisional estimate of 10 RPS. The report makes no claim about untested
rates or sustained operation beyond the recorded measurement windows.
Regenerate from stored evidence with `themis report <sweep-directory>`.
The existing `--no-diagnostics` flag skips both sweep analyses.

### Synthetic length sweeps

To use generated inputs, copy the included benchmark to `bench/length.yaml`.
Remove `dataset`, replace `prompt_template`, and add `workload` as follows.
Keep `scorer: classification` and the other benchmark settings.

```yaml
prompt_template: "Return only the last word: {input}"
workload:
  type: synthetic
  target_input_tokens: 128
  case_count: 2
  seed: 42
```

Save this sweep in the repository root and use the same `themis run` command:

```yaml
benchmark: bench/length.yaml
parameters:
  - name: workload.target_input_tokens
    values: [128, 512]
  - name: max_output_tokens
    values: [8, 32]
```

The generator draws one common color word per target input unit and expects
the final word as the answer. The target is approximate, not a tokenizer
count. The default seed is 0 and the default case count is 1. Each distinct
workload is generated once and stored in the sweep manifest. Input and output
axes accept either `target_input_tokens` and `max_output_tokens` or their
qualified names `workload.target_input_tokens` and `generation.max_output_tokens`.

Before execution, Themis checks the target plus one unit per additional
UTF-8 byte of the formatted prompt, a 10% reserve on the target (rounded up),
and the output budget against `generation.context_length`. This estimate
cannot guarantee a fit for every backend. Formatting must retain the input.

Each candidate reports its target and output budget. Per-model phase
statistics use backend-reported prompt and output counts, excluding missing
counts. `below_budget_sequence_indices` lists trials with a known output
count strictly below the budget; it is `null` if no counts are known.
The budget is a maximum. A short output does not establish why generation stopped.

### Resuming interrupted work

Use `themis resume <directory>` with the stored directory, not the original
YAML. For a standalone benchmark, select the directory containing
`manifest.json`. For a sweep, select the parent containing `sweep.json`.
Directories containing both manifests or neither are rejected.

```bash
uv run --frozen themis resume results/<run-id>
uv run --frozen themis resume results/<sweep-id>
```

Only missing trials run again. A sweep skips completed candidates, continues
an interrupted candidate, then executes pending candidates in order.

## Benchmark configuration

```yaml
name: sentiment-classification-v1
ollama_base_url: http://127.0.0.1:11434
request_timeout_seconds: 60
response_mode: buffered

models:
  - qwen2.5:0.5b
  - llama3.2:1b

prompt_template: |
  Classify the sentiment as positive, negative, or neutral.
  Return only the label.
  Text: {input}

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

Important fields:

| Field | Description |
| --- | --- |
| `models` | Unique Ollama model names in execution order; at least two are required. |
| `prompt_template` | Prompt containing exactly one `{input}` field. |
| `dataset` | JSONL dataset path, resolved relative to the benchmark file. |
| `execution.mode` | `cold` or `warm`. |
| `execution.warmup_runs` | Must be `0` for cold runs and at least `1` for warm runs. |
| `execution.repetitions` | Number of measured runs for every case and model. |
| `response_mode` | `buffered` or `streaming`. |
| `ollama_base_url` | Ollama server base URL. |
| `request_timeout_seconds` | Positive timeout applied to Ollama requests. |

Unknown fields and invalid combinations are rejected before execution.

## Dataset format

Datasets use one JSON object per line:

```jsonl
{"id":"sentiment-001","input":"The service was excellent.","expected":"positive"}
{"id":"sentiment-002","input":"Nothing stood out.","expected":"neutral"}
{"id":"sentiment-003","input":"It broke immediately.","expected":"negative"}
```

Each case requires a unique, non-empty `id`, `input`, and `expected` value. Classification uses case-insensitive exact matching after trimming whitespace.

## Execution modes

Themis processes models sequentially. It schedules cases and repetitions in
declared order; concurrent requests may finish out of order.

- **Cold:** unloads the model between measured requests so model loading is included in every run. Cold mode requires zero warm-ups.
- **Warm:** unloads the model once, performs unmeasured warm-ups, keeps it resident during measured requests, and unloads it afterward.
- **Buffered:** receives one complete Ollama response.
- **Streaming:** consumes NDJSON chunks and measures TTFT at the first non-empty output chunk.

Warm-ups, lifecycle requests, scoring, persistence, and aggregation are excluded from measured client latency.

### Request arrivals

Without a scalar request rate or burst schedule, requests run closed-loop as capacity
becomes available. To schedule a finite warm workload at a mean rate:

```yaml
execution:
  mode: warm
  warmup_runs: 1
  repetitions: 10
  client_concurrency: 4
  request_rate_per_second: 5
  arrival_distribution: gamma
  arrival_seed: 42
  gamma_shape: 2.0
```

For rate λ, `deterministic` (default) spaces requests 1/λ seconds apart.
`poisson` uses exponential gaps of mean 1/λ. `gamma` requires a positive,
finite shape k and uses scale 1/(λk). Omit `gamma_shape` for other modes.
Random schedules use a local integer seed (default 0). Rate scheduling
cannot be combined with cold mode or `client_concurrency_levels`.

For alternating Poisson traffic, use `bursty`. Do not set or sweep
`request_rate_per_second` alongside it:

```yaml
execution:
  mode: warm
  warmup_runs: 1
  repetitions: 10
  client_concurrency: 4
  arrival_distribution: bursty
  arrival_seed: 42
  burst:
    base_rate_per_second: 2
    burst_rate_per_second: 12
    base_duration_seconds: 4
    burst_duration_seconds: 1
```

Rates and durations must be positive and finite, with burst rate above base
rate. Durations are rounded to nanoseconds (minimum 1 ns). Each cycle starts
with base traffic, then switches to burst traffic. A deadline exactly on a
boundary belongs to the new period. Gaps can cross multiple cycles. The
offered rate is the duration-weighted mean, here (2 × 4 + 12 × 1) / 5 = 4 RPS.
The workload still ends after the planned trial count.

Bursty runs save each original deadline, period, and zero-based cycle index.
Delays and resume do not change these labels. Reports retain overall throughput
and group latency, TTFT, scheduling delay, and failure rate by scheduled
period across cycles. An unobserved period is `null` (`n/a` in the CLI).

The first request starts immediately. Themis stores the finite schedule in
`manifest.json` as `arrival_offsets_ns` and replays it for each model.
At the concurrency limit, requests wait without shifting later deadlines.
Scheduling delay measures lateness at submission. Resume rebases the first
missing arrival to zero and preserves the gaps between remaining deadlines.

Reports distinguish the configured mean (offered RPS), realized scheduled
RPS, and completed requests per measured second (achieved RPS). Scheduled
RPS divides the total number of recorded within-segment intervals by the
sum of their scheduled spans, excluding interruption downtime. It is
undefined when those spans total zero.

## Metrics

| Metric | Meaning |
| --- | --- |
| Client latency | Complete measured request and response time. |
| TTFT | Time from request start to the first non-empty streamed output chunk. |
| Load duration | Model-loading time reported by Ollama. |
| Prompt throughput | Prompt tokens divided by prompt-evaluation time. |
| Output throughput | Generated tokens divided by generation time. |
| Accuracy | Correct exact-match responses divided by evaluated responses. |

Each model and load phase has per-trial distributions for client and backend
durations, TTFT, load time, prompt and output durations and token rates, and
scheduling delay. `observation_counts` lists valid and missing counts by metric.
Missing values are excluded; zero is valid. Failed trials lack inference
measurements but can still contribute a recorded scheduling delay.

### Latency breakdown

Results and reports include `latency_breakdown` per model and load phase.
Each component gives a median, nearest-rank p95 and valid sample count.
Themis computes differences **within each trial**, then aggregates them.
JSON durations are nanoseconds; console durations are milliseconds.

- Scheduling delay ends at submission. Request latency covers the backend
  call through the complete response. For scheduled traffic, their sum
  reconstructs scheduled arrival to completion, excluding the unmeasured
  handoff from submission to request start. Closed-loop runs have neither
  a scheduling delay nor a scheduled arrival.
- Ollama reports total, loading, prompt evaluation (prefill) and generation
  (decoding) durations. Themis treats these three phases as distinct for
  the same generation request. The unattributed duration is total minus
  all three phases, only when all are present and fit within the total.
  Durations alone cannot independently verify phase boundaries. The
  OpenAI-compatible adapter does not report these durations.
- Client minus backend is request latency minus backend total. Neither
  difference identifies network time or server queueing. TTFT and streaming
  duration overlap the request and are never added as phases.

Negative differences are excluded from the affected summary, not rounded
to zero. `inconsistencies` records the trial sequence index, relationship
and signed difference, including TTFT longer than the request. A component
with no valid samples is `null`.

### Streaming metrics

Successful streaming trials store `stream_timing` once per trial. Arrival
offsets are monotonic nanoseconds from request start, observed when the
adapter yields non-empty text. Whitespace counts; empty, metadata-only and
terminal events do not. Text on a terminal event still counts for TTFT.
Buffered and older records without offsets have no streaming statistics.
Incomplete streams contribute failures, not partial timing samples.

- **Streaming duration** spans the first and last timed chunks and is null
  with fewer than two chunks.
- **Inter-chunk latency** is the difference between consecutive offsets in
  one response. Reports pool these gaps within each model and load phase
  for the sample count, median, p95 and maximum, never across responses.
- **Estimated time per output token (TPOT)** is streaming duration divided by
  (reported output tokens − 1). It requires a positive span, timed text
  covering the full response and at least as many reported tokens as timed
  chunks. Otherwise it is null. Chunks can batch tokens, so this is not a
  measurement of individual token arrivals.

### Request-level goodput

Add any combination of these requirements to a benchmark or sweep base file.
Omit `objectives.request` to disable goodput.

```yaml
objectives:
  request:
    max_request_latency_ms: 1500
    max_scheduled_to_completion_ms: 2000
    max_ttft_ms: 250
    max_estimated_tpot_ms: 50
    require_correct: true
```

Limits are inclusive, finite and positive. Each successful request must meet
every active requirement. Request latency uses client time. Scheduled latency
adds that request's scheduling delay and requires scheduled traffic. TTFT and
estimated time per output token use recorded streaming measurements.
Correctness uses the scorer's pass flag.

Reports count qualifying, violating, failed and unevaluable requests separately.
One request can violate multiple requirements. A known violation is decisive
even when another measurement is missing. Otherwise, missing required evidence
makes the request unevaluable and the group rate unavailable (JSON `null`).

Goodput divides qualifying requests by measured wall seconds for each candidate,
model, execution mode and concurrency level. Each execution segment contributes
the span from first measured start through last finish, including failed requests
and drain. This excludes warm-up, interruption gaps and reporting. Empty groups
and groups with a zero-length segment have no rate. Run `themis report` to
regenerate these statistics offline, including with `--no-diagnostics`.

### Statistical definitions

For n valid values, the arithmetic mean is Σx/n, sample variance is
Σ(x − mean)²/(n − 1), and sample standard deviation is its square root.
The coefficient of variation is standard deviation divided by mean (a ratio,
undefined for zero mean). Q1, p50, Q3 and p95 use the sorted value at
one-based rank ceil(n × p) for p = 0.25, 0.50, 0.75 and 0.95. IQR = Q3 − Q1.
Median averages the middle pair for even n, so it can differ from p50.
Empty distributions are null. A singleton has zero IQR and undefined
variance, standard deviation and coefficient of variation.

Report fields ending in `_per_second_distribution` give each valid trial
equal weight. The existing prompt and output token rates remain total tokens
divided by total duration in seconds, using only trials with a token count
and positive duration.

### Resource correlations

With `resources.enabled: true`, benchmark and sweep reports include
`resource_correlations` for each model and load phase. Each trial contributes
at most one pair per metric. Themis averages samples in its UTC interval
`[started_at, finished_at)` and pairs the mean with client latency, TTFT,
prompt or output tokens/s, or scheduling delay. Failed trials can contribute
only a recorded delay. The interval includes scoring; the delay precedes it.

Pearson's **r** measures linear association, not causation. Coverage is the
paired count divided by all recorded trials in that group. Fewer than two
pairs or a constant series produce a null coefficient. Themis neither
interpolates missing readings nor carries them across trials. Short trials
may have no samples; concurrent trials can share the same readings.

Each sweep candidate, execution segment and scheduled base/burst period
type is analyzed separately. CPU utilization, system RAM used, Themis RSS,
and each GPU's utilization and VRAM used describe the **benchmark host**.
These are not measurements of the inference server or its process.

### Performance diagnostics

Reports evaluate the following descriptive rules by default, after measurement.
Use `--no-diagnostics` with `run`, `resume` or `report` to skip evaluation and
omit the diagnostics section for that invocation. This does not change
measurements, resource collection, statistics or already completed child runs.
Regenerate findings offline with `themis report <directory>`.

| Symptom | Minimum evidence and threshold |
| --- | --- |
| Dominant latency | At least 5 successful Ollama requests with complete, consistent timings. One component's median share of request latency is ≥60%. Components are loading, prefill, decoding, unattributed backend time and client minus backend. TTFT and streaming duration overlap them and are excluded. |
| Scheduling pressure | At least 5 scheduled submissions, including recorded failures, with median scheduling delay ≥50 ms. |
| Irregular streaming | At least 3 completed streams contributing at least 20 inter-chunk gaps in total. Pooled nearest-rank p95 is ≥100 ms and ≥3 times the median. |
| High utilization | At least 5 distinct sample timestamps within trial intervals, with median utilization ≥90% for benchmark-host CPU, individual GPU or individual VRAM used/total. System RAM and RSS lack capacity denominators. |
| Sustained degradation | Three consecutive windows of 5 successful trials each, ordered by UTC start then sequence index. Both later median request latencies are ≥1.5 times the first. Windows start every 5 trials. A failure or tied starts across window boundaries invalidates that comparison. |

Rules run separately by candidate, model, mode, load phase, execution segment
and scheduled burst period and cycle. The first sustained change is reported.
Checks distinguish `observed`, `not_observed`, `insufficient` and `incompatible`;
an empty group has no checks. Evidence and limitations accompany findings.
These thresholds are heuristics, not service objectives. Input mix, output
length and chunk batching can affect observations. A dispatch constraint is
only a hypothesis. Neither host utilization nor correlation identifies a cause.

## Result files

```text
results/<run-id>/
├── manifest.json
├── trials.jsonl
├── resources.jsonl  (when monitoring is enabled)
├── result.json
└── report.json
```

- `manifest.json` records configuration, environment details, timestamps, and run state.
- `trials.jsonl` stores each measured success or failure immediately.
- `result.json` contains the complete successful run and its summaries.
- `report.json` is regenerated offline from the manifest, trials and available resource samples.

Completed trials remain available if a later trial fails or the run is interrupted.
Only runs or sweeps marked `interrupted` can be resumed. A failed run is terminal.

## Development

```bash
uv lock --check
uv run --frozen pytest
uv run --frozen ruff check src tests trials
uv run --frozen ruff format --check src tests trials
```

## Current scope

`themis report` accepts a sweep or an individual benchmark directory.
`themis compare` compares individual runs; pass child run directories to
compare two sweep candidates.
