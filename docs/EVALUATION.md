# Evaluating pithos agents and workflows

`pithos.eval` is the evaluation suite for pithos agents, teams, and
flowcharts.

## Quick start

```powershell
.\.venv\Scripts\Activate.ps1
pithos-eval list-suites
pithos-eval run --config configs/eval/example.yaml
pithos-eval report --run-dir "<run-directory>"
```

The [example](../configs/eval/example.yaml) runs three built-in cases on
Qwen3.8-27B via a running llama.cpp server at `http://127.0.0.1:8080`.
Server mode does not load another copy of the model or require `llama-cpp-python`.
Change `model` and `base_url` to match your server. For Ollama, use
`provider: ollama`, set `model` to a local tag, and remove `base_url`.
The CLI prints the run directory before execution. Use a new directory
for each independent experiment; see **Resume** below.

## Download once, run offline

```powershell
python -m pip install -e ".[eval]"
pithos-eval datasets list
pithos-eval datasets install mmlu arc-challenge gsm8k
pithos-eval datasets preview mmlu --limit 2 --offline
pithos-eval run --model Qwen3.8-27B-UD-Q3_K_XL --provider llamacpp --base-url http://127.0.0.1:8080 --suite reasoning --sample-size 10 --seed 42 --offline
pithos-eval run --model qwen3.8:latest --suite smoke --max-cases 1
pithos-eval compare planner reflector --suite arc-challenge --max-cases 5 --offline
```

`run --model` defaults to Ollama. `--base-url` selects llama.cpp server
mode; `--provider llamacpp` without a URL uses an in-process GGUF path.
For `--config` runs, put `provider`, `base_url` and optional `backend_options`
on each inline agent subject. `compare` takes at least two
registered agent names; replace the example names with your own. Both
shortcuts default to one round of `smoke` (the built-in linguistic dataset).
`reasoning` runs the following pinned Hugging Face **test** splits. Each
dataset name is also a valid suite on its own.

| Name | Source and configuration | Cases | License | Standardization |
|---|---|---:|---|---|
| `mmlu` | [cais/mmlu](https://huggingface.co/datasets/cais/mmlu), `all` | 14,042 | MIT | Preserve subject and zero-based answer index |
| `arc-challenge` | [allenai/ai2_arc](https://huggingface.co/datasets/allenai/ai2_arc), `ARC-Challenge` | 1,172 | CC BY-SA 4.0 | Map the answer key through the supplied labels |
| `gsm8k` | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), `main` | 1,319 | MIT | Extract the final number after `####` |

Installation is automatic on first use unless `--offline` is specified.
The optional PyArrow reader is needed only for installation. No dataset
scripts are run. The installer verifies the pinned Parquet shard hashes,
validates the rows, and caches standardized JSONL and a manifest under
`~/.cache/pithos/eval` by dataset, revision and adapter version. The
manifest records the source, split, license, counts and normalized checksum.
Invalid data fails installation rather than silently changing the denominator.
Use the same `--cache-dir` on install, preview and run to override the cache.
In offline mode missing or invalid entries fail without downloading.
This flag governs **datasets**, not connections made by configured subjects.

These are prompt-based evaluations, not reproductions of official leaderboard
protocols. Multiple-choice benchmarks preserve source order and ask for JSON
(`{"ANSWER":"B"}`). A bare valid letter is graded for accuracy separately
from JSON format compliance. GSM8K uses `numeric_match` on the marked answer
or a standalone number on the final line, not on intermediate calculations.

## Local capability suites

```powershell
pithos-eval run --model Qwen3.8-27B-UD-Q3_K_XL --base-url http://127.0.0.1:8080 --suite capabilities --offline
```

`capabilities` combines these three original six-case suites. Select one
by name with `--suite` or list them under `suite` in YAML. No dataset
download or judge model is required. These are focused diagnostics, not
official IFEval or function-calling leaderboard scores.

| Suite | Task / grader | What passes |
|---|---|---|
| `instructions` | `free_form` / `instruction_constraints` | All specified constraints on words, case, lines, prefixes or occurrences hold. |
| `tool-selection` | `free_form` / `tool_selection` | One JSON object has exactly `tool` and `arguments`, with the requested name and typed values. Abstention uses `null` and `{}`. |
| `recall` | `memory_recall` / `context_recall` | After the setup turns, return only the current facts in order, separated by `\|`. Casing and whitespace are normalized; stale or extra facts fail. |

The synthetic tool grader checks output without dispatching calls. Use a
tool-free model subject, not an agent independently configured to execute
tools. Recall measures conversation context with distractors and corrections,
not cross-session database retrieval. Generated-code execution is **not**
enabled; see the [separate runner proposal](EVAL_CODE_RUNNER_DESIGN.md).

## WebGUI

Open **Development → Benchmarks → New Benchmark → Quick Run**. The form
defaults to the local llama.cpp server and the small built-in `smoke` suite.
Select a model, suite, sample size, seed, rounds and timeout. Offline dataset
mode is on by default. **Install** explicitly fetches a pinned split into
the same default cache as the CLI; **Preview** reads cached rows without
downloading. Selecting an uncached split blocks offline launch. Disabling
offline mode permits first-use installation. Dry runs still invoke the model.

Results include accuracy and macro average, dataset scores, pass rates,
format compliance where measured, error and timeout counts, and latency
percentiles. Export summary and dataset CSVs separately. Select a saved
run in the sidebar for case details. Existing YAML and custom JSON runs
remain available in the other tabs.

### Local datasets

An explicit task's `dataset.path` accepts JSON arrays or streaming JSONL.
Use `type: multiple_choice` with `grader: {type: letter_match}` or
`type: free_form` with `grader: {type: numeric_match}` for these respective
examples (one schema per file):

```json
{"id":"demo:1","type":"multiple_choice","question":"2 + 2?","choices":["3","4"],"answer_index":1,"metadata":{"dataset":"demo","subject":"math"}}
```

```json
{"id":"sums:1","type":"free_form","question":"2 + 2?","correct_answer":"4","metadata":{"dataset":"sums"}}
```

Legacy `multiple_choice` lists with `correct_answer` text and MMLU-style
`choices` with integer `answer` are also supported. Multiple-choice rows
require 2–26 nonempty options. Provide unique string IDs; omitted IDs are
generated from row positions. Invalid or ambiguous answers are reported
with row context. Custom multiple-choice datasets shuffle deterministically
unless `shuffle_choices: false` is set in the dataset spec.

## Concepts

| Concept | Type | Responsibility |
|---|---|---|
| **Subject** | `pithos.eval.subjects.Subject` | A thing under test — `AgentSubject`, `FlowchartSubject`, `TeamSubject`. |
| **Task** | `pithos.eval.tasks.Task` | A dataset + grader bundle. Built-ins: `multiple_choice`, `free_form`, `tool_use`, `memory_recall`, `self_reflection`. |
| **Grader** | `pithos.eval.graders.Grader` | Scores a `TaskCase` output. Built-ins: `letter_match`, `exact_match`, `regex_match`, `llm_judge`, `composite`, `tool_trace`, `memory_recall`. |
| **Analyzer** | `pithos.eval.trace.analyzers.Analyzer` | Inspects an `EvalTrace` for trajectory issues (loops, redundant calls, tool hallucination, cost spikes, latency). |
| **Runner** | `pithos.eval.runner.EvalRunner` | Iterates `rounds × subjects × tasks × cases`, retries on failure, writes resumable JSONL. |
| **Reporter** | `pithos.eval.reporter.Reporter` | Aggregates case records by subject and dataset, plus C.L.A.S.S. (Cost, Latency, Accuracy, Stability, Security). |

## YAML schema

Use `suite: reasoning`, `suite: smoke` or `suite: [mmlu, gsm8k]` instead
of, or alongside, explicit tasks. Names must not collide. An example:

```yaml
name: qwen-reasoning
subjects:
  qwen:
    model: Qwen3.8-27B-UD-Q3_K_XL
    provider: llamacpp
    base_url: http://127.0.0.1:8080
    temperature: 0
suite: [mmlu, arc-challenge, gsm8k]
offline: true
execution:
  rounds: 3
  sample_size: 20
  seed: 42
  timeout: 300
  isolate_cases: true
```

Use `cache_dir` at the top level for a custom cache. YAML defaults to
three rounds. `sample_size` selects up to that many cases **per task**,
balancing subjects or categories where present. A fixed seed selects
the same cases and order across all subjects and rounds. Without sampling,
`--max-cases` takes a prefix and stops reading JSONL early. With sampling,
it caps the sample size; selection scans the split. Sampling is not a
guarantee of deterministic model output.

`timeout` is a positive wall-clock limit in seconds per subject attempt.
A blocked call is not forcibly terminated. Until it returns, that subject
cannot run another attempt; affected cases are recorded as errors. Execution
failures score zero and make `run`/`compare` exit nonzero. Setup turns share
the graded case's context. Separate attempts get fresh conversations by
default; `isolate_cases: false` opts into shared history. This does not
reset external databases, persistent memory or arbitrary injected state.

Team subjects accept `type: team`, `coordinator_model`, and a `workers`
mapping from worker name to model tag or `{model: ..., provider: ...}`.
Optional keys include `coordinator_provider`, `max_rounds`, and
`completion_check`. Use explicit tasks when customizing the grader:

```yaml
name: example

subjects:
  planner:
    type: agent
    agent: planner            # configs/agents/planner.yaml
  reflector_flow:
    type: flowchart
    flowchart: simple_reflect
    agents: [planner, reflector]

tasks:
  linguistic:
    type: multiple_choice
    dataset: { type: multiple_choice, builtin: linguistic_basic }
    grader:  { type: letter_match }
  tool_basic:
    type: tool_use
    dataset: { type: tool_use, builtin: tool_use_basic }
    grader:  { type: tool_trace }
  memory_basic:
    type: memory_recall
    dataset: { type: memory_recall, builtin: memory_recall_basic }
    grader:  { type: memory_recall }

analyzers:
  - { type: loop_detector }
  - { type: redundancy }
  - { type: tool_hallucination }
  - { type: cost }
  - { type: latency }

execution:
  rounds: 3
  num_retries: 1
  parallelism: 4

output:
  base_dir: ./results
```

## Built-in datasets

Located under `src/pithos/eval/datasets/builtins/` and accessible via
`{"builtin": "<name>"}`:

* `linguistic_basic` — 30 multi-choice linguistic reasoning items.
* `tool_use_basic` — 8 cases asserting which tools a subject should call.
* `memory_recall_basic` — 6 two-turn recall scenarios using
  `setup_prompts` to seed information in turn 1.
* `self_reflection_basic` — 6 planted-error prompts requiring
  self-correction.

## CLI

| Command | Purpose |
|---|---|
| `pithos-eval list-suites` | Show predefined suites and task types. |
| `pithos-eval datasets list/install/preview` | Discover, cache and inspect standardized test splits. |
| `pithos-eval list-configs [--dir configs/eval]` | List YAML configs in a directory. |
| `pithos-eval run --config <yaml>` | Execute YAML. Supports `--rounds`, `--max-cases`, `--sample-size`, `--seed`, `--timeout`, `--offline`, `--cache-dir`, `--resume <dir>`, `--output-dir`, `--price-map`. |
| `pithos-eval run --model <tag> --suite <name>` | Run a local model without writing YAML. |
| `pithos-eval compare <agent1> <agent2> --suite <name>` | Compare registered agents on the same cases. |
| `pithos-eval report --run-dir <dir>` | Re-aggregate an existing run into JSON and two CSV files. |
| `pithos-eval analyze --run-dir <dir>` | Alias for `report` in v1. |

## Run artifacts

```
<output.base_dir>/<YYYY-MM-DD>-<name>-<run-id>/
  manifest.json
  cases/
    round_1/<subject>__<task>.jsonl
    round_2/...
  stats/
    report.json
    class_report.csv
    dataset_report.csv
```

`accuracy_mean` pools all case scores (0–100). `macro_accuracy` gives
each dataset equal weight. `per_dataset_stats` in JSON and the dataset
CSV include total and unique case counts, scores, pass and format compliance
fractions, error and timeout counts, median and p95 latency. Bootstrap
intervals resample question means, grouping repeat rounds. The reporter
automatically computes stability across rounds. Tool grading uses
ordered recorded outcomes, not raw command arguments. `--dry-run` **still
executes** the subjects but writes no run results.

### Resume

New CLI invocations start fresh by default (`--no-resume` is still accepted).
To resume an interrupted run, repeat the original command with
`--resume "<run-directory>"`. The manifest checks the configured subjects,
tasks, execution settings, prices and selected case contents before reusing
completed records, including failures. Use the same options and avoid
concurrent writers to one run. A changed selection or missing manifest is
rejected; older runs can still be read with `report`. Mutable model tags
should be pinned externally for reproducibility.

## Programmatic usage

```python
from pithos.eval import EvalRunner, Reporter
from pithos.eval.config import EvalConfig

cfg = EvalConfig.from_yaml("configs/eval/example.yaml")
records = EvalRunner(cfg).run()
report = Reporter(cfg.name, rounds=cfg.execution.rounds).build_report(records)
```
