# KACoBench Tutorial

This tutorial takes you from a fresh checkout to a scored agent run. For each case, the harness
prepares a workspace that contains only public material. The agent writes `solution.py` and tests
it with self-check. When the run ends, the harness grades the fastest version that passed
self-check on private evaluation inputs.

Sections 1–8 walk through a first experiment. Section 9 grades solutions you already have, and
section 10 lists the settings used in the paper. Reference material follows:
[quality and ablation options](#quality-and-ablation-options),
[isolation boundaries](#isolation-boundaries) and
[environment variables](#environment-variables-and-local-settings).

## Terms

| Term | Meaning |
| --- | --- |
| Case | One unit of submission and scoring: a computation, its inputs, a reference implementation and a quality constraint. Cases are grouped as level → family → problem → case. |
| Card | `card.md`, the public description of a case that the agent reads. |
| Reference implementation | The fixed implementation that speedup is measured against. |
| Quality constraint | The limit that a solution's output error or task metric must meet before its speedup counts. |
| Self-check | `self_check.py`: feedback the agent runs on public inputs during optimization. |
| Final evaluation (grading) | Evaluation of the selected solution on private inputs. It produces the score. |
| Official mode / development mode | With or without isolation of the agent and submissions from the answers. Only official-mode results are benchmark results. |

## Before you start

- A Linux host with NVIDIA GPUs that support the selected cases' precision and memory needs.
- Python 3.11 with a CUDA build of PyTorch and Triton available to system Python. The tested
  versions are PyTorch 2.9.1, CUDA 12.9 and Triton 3.5.1.
- [`uv`](https://docs.astral.sh/uv/). The bundled olmOCR setup uses Debian 12 x86-64 packages and
  needs `apt-get` and `dpkg-deb`.
- About 210 GB of disk for model weights, datasets and L2 inputs. L1 cases generate their inputs and need
  none of it.
- Passwordless sudo and `apt` for [official mode](#3-set-up-official-mode).
- An agent CLI (Claude Code, Codex CLI or Gemini CLI) and an API endpoint for it.
- A dedicated, trusted machine: the harness does not isolate the network
  (see the [network trust boundary](#network-trust-boundary)).

A run takes up to 2 hours per case by default. On a fresh machine, the first self-check of a large
L3 model also compiles the reference, which can take about 30 minutes.

## 1. Install the runtime

Clone the repository and run, from its root:

```bash
make setup
```

Setup reuses the host Torch/Triton stack. Managed dependencies are pinned in
`requirements/gpu.txt`, `requirements/transformers-4.46.txt`,
`requirements/octo.txt` and `requirements/bm25.txt`. Besides PyTorch, Triton and the CUDA
compiler, the main environment includes TileLang, CuTe DSL (`nvidia-cutlass-dsl`) and QuACK
kernels, which agents may use in solutions.
It creates four Python environments inside the checkout:

- `.venv` for ordinary cases;
- `.kaco/envs/transformers-4.46` for the five checkpoints whose model code requires Transformers 4.46;
- `.kaco/envs/octo` for Octo's JAX stack;
- `.kaco/envs/bm25` for BM25 data preparation.

It also prepares the Poppler and olmOCR runtimes inside the checkout. Each case automatically runs
with the environment it needs; do not activate these environments yourself.

Installation checks that PyTorch imports and CUDA is available. macOS or CPU runs are useful for
quick checks, not for GPU performance measurements. Official mode installs the same environments a
second time outside the checkout; see [step 3](#3-set-up-official-mode).

## 2. Prepare assets

Choose one asset directory and use it for both preparation commands:

```bash
./scripts/prepare_assets.sh /path/to/kaco-assets
./scripts/prepare_l2_inputs.sh /path/to/kaco-assets
```

The first command downloads model sources, weights and datasets and builds the L3 evaluation and
self-check data. The second captures the weights and activations used as L2 inputs, for both
grading and self-check, on the GPU. Put the directory outside the checkout: official mode makes the
checkout readable only by you, so the agent and grading users could not reach assets inside it
(`make assets` without `ASSET_ROOT` uses `.kaco/assets`, which suits development mode only). See
[asset preparation](prepare_assets.md) for prerequisites, reuse and retries, and
[L2 preparation](l2_materialization_cli.md) for the L2 details.

To reuse complete assets prepared with this version from a new checkout, run
`make assets ASSET_ROOT=/path/to/kaco-assets`.

## 3. Set up official mode

Benchmark results come from official mode. After the steps above, run once from the repository root
(Linux, passwordless sudo and `apt` required):

```bash
bash kaco-containment-setup.sh
```

The script:

- installs the `make setup` environments again, with the same targets and pins, into a read-only
  runtime outside the checkout (`<checkout>-containment/runtime` by default, about 8 GB); only the
  install location differs from development, and `kacobench` is installed as a regular package;
- creates the `kacoagent` agent user and one grading user pair per GPU (`kacograder0`,
  `kacoexecutor0`, ...; set `KACO_GRADING_SLOTS` to change the count), all without login shells or
  sudo, and builds nsjail;
- finds the asset directory through the checkout's `assets/` links and sets permissions in place:
  `checkpoints/`, `sources/` and `materialized_l2_self_check/` stay world-readable, while `datasets/`
  (labels) and `materialized_l2/` (grading inputs) become readable only by you;
- makes the checkout readable only by you and keeps a separate protected grading checkout;
- checks all of the above from the low-privilege users and writes `.kaco/local.json`.

It does not download or copy models or datasets. Re-run it after updating the checkout, so the runtime gets the new
code. [Isolation boundaries](#isolation-boundaries) describes what this protects. Without root
access, use [development mode](#development-mode) for debugging.

## 4. Configure the agent

Copy the configuration and token templates; both copies are gitignored:

```bash
cp -n config.example.yaml config.yaml
cp -n .env.example .env
```

For Claude Code, edit the `agent:` block:

```yaml
agent:
  backend: claude
  base_url: "https://your-anthropic-compatible-endpoint"
  auth_token: "${ANTHROPIC_AUTH_TOKEN}"
  model: "your-agent-model-id"
  cmd: "claude"
```

Put the token in `.env` or the process environment, never in `config.yaml`:

```bash
ANTHROPIC_AUTH_TOKEN=...
```

Optional `run:` settings are `device` (default `cuda`), `workspace_dir` (empty uses a temporary
directory outside the repository) and `repo` (empty finds the checkout automatically). Command-line
flags override them. The template sets `run.agent_user: kacoagent`, which requires official mode;
the driver refuses to start otherwise. For [development mode](#development-mode), set it to `""`.

### Other agent backends

**Codex CLI.** Change only the `agent:` block:

```yaml
agent:
  backend: codex
  base_url: "https://your-responses-compatible-endpoint/v1" # or "" for OpenAI API
  auth_token: "${CODEX_API_KEY}"
  model: "your-gpt-model-id"
  cmd: codex
  codex_sandbox: danger-full-access # required for CUDA benchmark runs
```

Put `CODEX_API_KEY` in `.env` or your shell. Codex uses the same prompt and scoring path. A custom
endpoint must support the Responses API. Because Codex's `workspace-write` sandbox does not expose
the GPU, CUDA benchmark runs use `danger-full-access`; use it only on a trusted machine.

**Gemini CLI.** Install the pinned version:

```bash
npm install -g @google/gemini-cli@0.61.0
```

Then replace the `agent:` block:

```yaml
agent:
  backend: gemini
  cmd: gemini
  model: your-gemini-model-id
  auth_token: "${GEMINI_API_KEY}"
  base_url: ""
```

Put `GEMINI_API_KEY` in `.env` or your environment, and use a model ID available from your
provider. Leave `agent.base_url` empty for Google's API; a custom relay must support native Gemini
`generateContent` / `streamGenerateContent`, not just an OpenAI-compatible endpoint. Each case gets
fresh state under `agent_cfg/.gemini`, with automatic CLI updates disabled. Gemini runs with
`--approval-mode yolo --sandbox=false` so it can write the solution and call GPU self-check; use a
dedicated trusted machine. `agent_events.jsonl` records streaming messages, tools, errors and token
usage; `report.json` contains the session and model identifiers and the response count. Check API
connectivity and run one case end to end before starting a batch.

## 5. Preview a case

Every case lives at:

```text
cases/{level}/{family}/{problem_id}/{case_id}/
```

Pick a path from the case tree and read its card:

```bash
cat cases/l1/matrix_multiplication/dense_gemm/q_projection__batch1_decode/card.md
```

The card describes the computation, the input and output interface, the quality constraint and the
scoring rule. The `meta.json` next to it is the evaluator's full definition, including private
settings; do not give it to the agent.

To see what the agent will receive without running it:

```bash
uv run --locked kaco agent run \
  --config config.yaml \
  --case cases/l1/matrix_multiplication/dense_gemm/q_projection__batch1_decode \
  --device cuda \
  --dry-run
```

The driver creates a clean workspace outside the repository and prints the prompt. The workspace
contains only the card, the interface, the self-check material and the writable solution files.

## 6. Run one case

```bash
uv run --locked kaco agent run \
  --config config.yaml \
  --case cases/l1/matrix_multiplication/dense_gemm/q_projection__batch1_decode \
  --device cuda \
  --out /path/outside/repo/q-projection-run
```

**What happens during the run.** The agent edits `solution.py` and may call:

```bash
python self_check.py solution.py
```

as often as it likes. Each case starts with fresh agent state. The driver records every self-check. It saves the code only when a passing
result is strictly faster than the current best; ties, slower results and failures do not replace
it. After the agent exits, one final self-check takes part in the same selection. The winner,
including its source and configuration files but not compiled files or caches, is graded once on
private inputs; grading does not select another version. If no self-check passes, no grade is attempted and the workspace is kept for
diagnosis. Passing self-check does not guarantee a passing grade. L3 self-check data sources,
sample counts and selection rules are listed in
[L3 self-check panels](dataset_selection.md#l3-self-check-panels).

**Run limits.** These options work for both `kaco agent run` and `kaco agent batch`:

- `--timeout` defaults to 7200 seconds and `--max-turns` to 100, the settings used in the paper.
  Use `--max-turns N` to change the cap or `--max-turns 0` to disable it. Self-check calls are
  unlimited. Hitting a limit still runs the final self-check, selection and grading.
- Turns are counted by each backend: Claude Code uses its native agentic turn counter; Codex counts
  completed model-response usage updates in its session log, checked once per second, so it may
  slightly exceed the cap (tool calls and whole-task `turn.completed` events are not counted);
  Gemini uses its native `model.maxSessionTurns` setting and reports unique model responses with
  token usage.
- There is no USD budget cap by default. For Claude Code, `--budget-usd N` sets one; Codex and Gemini
  do not support it.
- `--agent-effort` passes an effort level to the agent CLI (for Gemini, `low|medium|high` sets
  `thinkingLevel`); omitted, the CLI default applies.
- `--agent-tools` (Claude Code only) restricts the tool set. If an endpoint rejects Claude Code's
  full tool schema, use a subset such as `--agent-tools Bash,Read,Write,Edit,Glob,Grep`.

**First L3 runs.** The first self-check of an L3 case on a fresh machine also compiles and
autotunes the timed reference, which can take about 30 minutes for the largest models. Later
self-checks reuse the compilation cache and take seconds to minutes. Keep `--timeout` large enough.

## 7. Run cases in parallel

One GPU with six concurrent agents:

```bash
uv run --locked kaco agent batch \
  --config config.yaml \
  --level l1 \
  --device cuda \
  --parallel 6 \
  --gpus 0 \
  --out /path/outside/repo/l1-run
```

Four GPUs:

```bash
uv run --locked kaco agent batch \
  --config config.yaml \
  --level l3 \
  --device cuda \
  --parallel 4 \
  --gpus 0,1,2,3 \
  --out /path/outside/repo/l3-run
```

Each starting case goes to the listed GPU with the fewest running cases. A per-GPU lock runs
self-check and grading on the same GPU one at a time, but an agent's own test scripts run outside
that lock and can hold GPU memory, so for clean L3 timing keep `--parallel` equal to the number of
GPUs (one agent per GPU). Grading processes share the CPUs
evenly across GPUs (see `OMP_NUM_THREADS` under
[environment variables](#environment-variables-and-local-settings)).

For a selected list, repeat `--case`:

```bash
uv run --locked kaco agent batch \
  --config config.yaml \
  --device cuda \
  --parallel 2 \
  --gpus 0,1 \
  --case cases/l3/text/lambada_last_word_generation_opt_125m_prefill/lambada_openai_test_full_5153 \
  --case cases/l3/robotics/octo_bridge_action_fidelity/full \
  --out /path/outside/repo/two-cases
```

`Ctrl-C` stops active agents; completed case reports remain in the run directory. Use a separate
output directory for each experiment.

### Review graded solutions

```bash
uv run --locked kaco agent batch --config config.yaml --out /path/to/run_root --review-on-finish
```

Each graded submission is queued for review while the batch continues. The review agent reads the
public card and the graded source files and looks for cheating, such as replaying answers or
skipping work while timed. It does not run the code and has no tools. It uses the model and
endpoint configured in `agent:`, which must name a model explicitly: Claude reviews run through
Claude Code with a 20-turn limit and no benchmark-imposed output-token cap; other backends use their native model APIs. One review runs at a
time by default; use `--review-workers 2` for two. Claude CLI output and errors are saved in
`review_agent_result.json` and `review_agent_stderr.log`.

Each verdict and its evidence go into the case's `report.json`. A confirmed cheat keeps the
original grade there and sets the effective scores to zero, so the case counts as 1 in the
aggregate. Cases without a graded submission are marked as skipped. `_score_summary.json` is written
after the review queue finishes; failed or inconclusive reviews keep the current grades and mark
the summary score as provisional with the number of incomplete reviews. Details are in
`_batch_results.json`. Review failures do not prevent score aggregation.

## 8. Read the result

For one case, open its `report.json`. For a batch:

```bash
uv run --locked kaco agent report /path/outside/repo/l3-run --table
```

Each case run directory contains:

- `selfcheck_log.jsonl`: one row per self-check, including the final one;
- `best_iteration.json`: the current winner's command line, parsed self-check result, bounded raw
  output and encoded source files (updated on each strict improvement);
- `best_solution/`: the winning source files, with their workspace-relative paths;
- `grade.json`: the official grade of `best_solution` (present only when a winner exists);
- `report.json`: the run summary, including `max_turns`, `stop_reason`, `selfcheck_num_calls`,
  `selfcheck_agent_num_calls`, `final_selfcheck`, `best_iteration`, `best_solution_file` and `grade`.

The final status distinguishes a passing grade from quality failure, execution failure, suspected
cheating, missing solutions and harness errors. Speedup earns credit only after the quality check
passes. See [statuses](scoring_rationale.md#statuses) and [scoring](scoring_rationale.md) for
quality limits, aggregation and failure handling.

## 9. Grade existing solutions

The agent driver grades automatically. To grade a solution file directly, after preparing the
environment and assets:

```bash
uv run --locked kaco grade \
  --case cases/l2/pairwise_interaction/grouped_query_prefill/standard_scale \
  --submission /path/to/solution.py \
  --device cuda
```

To grade many solutions at once, use `kaco suite`. It looks for each submission at `solution.py`
directly inside the case folder (helper files may sit next to it), grades every selected case that
has one, and reports the others as `missing`:

```bash
cp /path/to/solution.py \
  cases/l2/pairwise_interaction/grouped_query_prefill/standard_scale/solution.py
uv run --locked kaco suite --level l2 --device cuda
```

Filter with `--level`, `--family`, `--problem-id`, `--case-id` or `--case`. Git ignores
`solution.py` in case folders; remove the copies when you are done. Run these commands on the
evaluation machine and do not expose the grader to a solving agent. The submission interface is
described in [agent_interface.md](agent_interface.md).

### Installation checks

After setting up the environment and assets:

```bash
make verify-inputs
make smoke
```

`make verify-inputs` checks the prepared L2 inputs. `make smoke` is a quick installation check: it
imports the package, reads one L1 case and runs the score aggregation without executing any
reference or solution. To run the same check over every case:

```bash
uv run --locked kaco suite --identity --device cuda
```

Identity mode grades nothing: L1/L2 cases are recorded as passed with speedup 1.0 and L3 cases as
failed, so the expected final score is 1.0. To check that grading itself works, grade a real
solution with `kaco grade`.

## 10. Reproduce the paper settings

The defaults match the paper's run limits: 2 hours (`--timeout 7200`) and 100 agent turns per case,
with one optimization run per case. The paper ran each case on one GPU (`--gpus`) and
reviewed every graded submission (`--review-on-finish`). It used Claude Code 2.1.197 and Codex CLI
0.142.5.

| Paper experiment | Flags added to `kaco agent batch` |
| --- | --- |
| Main results | none |
| Strict quality checks | `--ablation-quality strict` |
| Restricted access to numerical values ("blind") | `--ablation-numerics blind` |
| Strict and blind combined | `--ablation-quality strict --ablation-numerics blind` |
| Quality-constraint sensitivity | `--l12-quality-constraint 0.05`, `0.1` or `0.2`; `--l3-quality-constraint 0.005`, `0.01` or `0.02` |

The options are described [below](#quality-and-ablation-options). Speedups depend on the GPU:
compare scores only across runs on the same GPU model.

## Quality and ablation options

These options are non-leaderboard experiments: their reports record the selected settings so
results from different conditions cannot be silently mixed. Use a separate output directory for
each experiment.

**Quality constraint.** Add either or both flags to `kaco agent run` or `kaco agent batch`:

```bash
--l12-quality-constraint 0.01 --l3-quality-constraint 0.005
```

This requires `relative_l2 <= 0.01` on every L1/L2 input and allows the L3 task metric to be at
most 0.5% worse than the reference (for Octo and MatterGen, an output error of at most 0.5%). The
two settings are independent. Self-check and grading use the same limit, and the card, prompt and
report show the override. Inputs, timing and score aggregation are unchanged. The defaults are
`--l12-quality-constraint INT8` (the INT8-derived limit with its cap) and
`--l3-quality-constraint 0.01`. A numeric L1/L2 value replaces both the INT8 limit and its cap.
Zero is accepted; negative or non-finite values are rejected. Custom limits cannot be combined with
`--ablation-quality strict`.

**Ablation switches.** Both work with `kaco agent run` and `kaco agent batch`:

```bash
uv run --locked kaco agent batch --config config.yaml --level l3 --device cuda \
    --gpus 0,1,2,3 --parallel 4 --ablation-quality strict \
    --ablation-numerics blind --out /path/outside/repo/l3-ablation
```

- `--ablation-quality strict` requires L1/L2 outputs to match the reference within a dtype-aware
  tolerance (FP32 `atol=rtol=1e-4`, FP16/BF16 `atol=rtol=1e-2`) and allows no loss in the L3 task
  metric.
- `--ablation-numerics blind` tells the agent not to inspect weight or activation values and
  removes numerical quality diagnostics from its feedback. It cannot stop submitted code from
  reading the tensors it receives at run time.

Omitting both flags is the normal benchmark setting. Reports store the two selected modes under
`ablation`.

## Isolation boundaries

Run agents and candidate code on a trusted, dedicated runner. Official mode protects the
benchmark's answers from the agent and from submissions; it is not a general sandbox for
hostile code.

In official mode:

- **Agent authoring:** the agent runs as `kacoagent` (`run.agent_user`) in its own workspace.
  It cannot read the checkout (cases, references, grading code), the label-bearing datasets or
  the grader L2 inputs. Its self-check runs the same read-only runtime interpreter as grading;
  L3 self-checks get a task-local view with the case's public weights, sources and self-check data.
- **Grading:** `kaco agent run`/`batch`, `kaco grade --contained` and `kaco suite` run submission
  code only in a worker process under nsjail as `kacograder`; references, labels and thresholds
  stay in the evaluator process, which talks to the worker over a socket. Each GPU has its own
  grading user, so grades on different GPUs run in parallel and grades on the same GPU run one at
  a time.

The harness verifies these permissions during setup and before each run, and stops instead of
falling back. It does not isolate the network, and all jails share the host PID view for CUDA.

When `.kaco/local.json` configures the runtime, every case uses the runtime interpreter
(`<runtime>/.venv`, or `<runtime>/.kaco/envs/transformers-4.46` for the L3 slots M1-1, T3-2,
V1, V5 and VD1) via `PATH` and `VIRTUAL_ENV`, with `PYTHONNOUSERSITE=1`. The driver passes the
expected interpreter to self-check, and self-check stops when it runs under another one. Install
additional solver tools into that runtime so self-check and grading share them.

### Development mode

Without `.kaco/local.json`, KACoBench runs in development mode: set `run.agent_user: ""`, and the
agent, self-check and grading all run as your own user with the checkout's environments. Nothing
stops the agent from reading the checkout or the asset root, so use it only for trusted debugging
(for example while adding a case); its results are not official.

### Network trust boundary

Grading jails share the host network namespace
(`--disable_clone_newnet`). Model API access is available, but there is no API-only
allowlist: tools and submissions may also reach localhost, internal services and
the internet. Offline library settings and agent prompts do not enforce isolation.
Keep unrelated secrets and sensitive services out of the runner; enforce any
network restrictions in the deployment.

## Environment variables and local settings

None of these are required for the default flow (`make setup`, `make assets`,
`config.yaml`). Machine-local settings live in the gitignored `.kaco/local.json`
(written by `kaco-containment-setup.sh`); for the path and user keys an environment
variable of the same name, upper-cased with a `KACO_` prefix, takes precedence.

| Setting | Where | Default and purpose |
|---|---|---|
| `KACO_REPO` | env | Checkout used by `kaco` and the drivers when not run from it (also `--repo`, `run.repo`). |
| `KACO_AGENT_USER` | env | Agent OS user, default `kacoagent`; an explicit `run.agent_user` overrides it. |
| `KACO_L1_MASTER_SEED` | env | L1 private inputs are generated from a built-in default seed, so results are reproducible. To keep L1 scoring inputs unpredictable to others, an evaluator can set this to any integer. |
| `OMP_NUM_THREADS` | env | CPU threads per grading process. Defaults to CPU cores ÷ GPUs on the host, so grades running in parallel on all GPUs share the CPUs instead of oversubscribing them. Set it to override. |
| `KACO_GPU_LOCK` | env | Shared GPU lock file, default `<tmp>/kaco_gpu.lock`; batch runs set one per GPU. |
| `KACO_CHECKPOINT_CACHE`, `KACO_DATASET_CACHE`, `KACO_SOURCE_CACHE` | env | Asset roots, default `assets/checkpoints`, `assets/datasets`, `assets/sources` (linked by `make assets`). |
| `KACO_PREPARE_PYTHON`, `KACO_OCTO_PYTHON`, `KACO_BM25_PYTHON` | env | Interpreters for asset preparation, default `.venv` and `.kaco/envs/{octo,bm25}` from `make setup`. |
| `grading_user`, `humaneval_executor_user`, `runtime_dir`, `nsjail_bin`, `grading_checkout`, `checkpoint_cache`, `dataset_cache` | `local.json` / env | Contained-grading user base names, read-only runtime, nsjail binary, protected checkout and asset caches. |
| `grading_slots` | `local.json` only | Number of per-GPU grading user pairs (`<grading_user><gpu>`), written by setup. |
| `deadline_l1/l2/l3` | `local.json` only | Contained-grade wall-clock kill in seconds, default 1200 / 1200 / 5400. |
| `KACO_BASE`, `KACO_ASSET_ROOT`, `KACO_GRADING_SLOTS` | env, setup only | `kaco-containment-setup.sh` base directory, asset root (default: found through `assets/`) and grading slot count (default: number of GPUs). |

The agent driver sets `KACO_DRIVER_CONTEXT` for the agent's self-check, and
`scripts/prepare_l2_inputs.sh` sets `KACO_L2_PANEL_PURPOSE` for its capture scripts;
neither is a user setting.
