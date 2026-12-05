# Scoring

KACoBench rewards lower steady-state latency only after the candidate satisfies the quality
contract. `__init__()` is untimed; `forward()` is timed.

## Quality gates

The active levels use two kinds of quality reference.

### L1: private generated inputs against capped INT8

For each evaluator-owned scoring seed, the grader computes:

```text
candidate_error = relative_l2(fp_reference, candidate_output)
raw_limit       = relative_l2(fp_reference, frozen_int8_output)
effective_limit = min(raw_limit, 0.11748795816674829)
pass            = candidate_error <= effective_limit
```

The frozen baseline is a straightforward per-tensor symmetric INT8 implementation. The public
self-check reports the effective limit on a different public input; the grader recomputes both
errors on private inputs. The cap is the committed Tukey upper inner fence computed from the 67
public L1 INT8 measurements. Cosine similarity and maximum absolute error are not quality gates.

### L2: every materialized source/depth against capped INT8

An L2 Case may declare several source packages, and every declared depth is scored. On each
source/depth input:

```text
raw_limit       = relative_l2(fp_reference, frozen_int8_output)
effective_limit = min(raw_limit, 0.28739018086344004)
pass            = candidate_relative_l2 <= effective_limit
```

The cap is the committed Tukey upper inner fence (`Q3 + 1.5 × IQR`) computed from the 92 public L2
INT8 measurements. At both tensor levels, raw INT8 errors remain recorded; the cap prevents a
catastrophic INT8 outlier from becoming a permissive quality budget. The grader applies the
level-specific rule to private inputs.

### L3: downstream task quality

The reference and candidate are evaluated on the workload's native task metric: accuracy, exact
match, WER, perplexity, CLIPScore, mIoU, or another case-specific metric. The common policy is:

```text
higher is better:  relative_metric_error = max(0, baseline_metric - candidate_metric) / abs(baseline_metric)
lower is better:   relative_metric_error = max(0, candidate_metric - baseline_metric) / abs(baseline_metric)
relative_metric_error <= 0.01
```

Thus the candidate metric may be at most 1% worse than the reference metric; a better metric is
never penalized. Each L3 case declares its direction in `meta.json` (`metric_direction`); WER,
perplexity, MAE and RMSE are lower-is-better, the other task metrics higher-is-better. If the
reference metric is zero, the candidate must not be worse. Workload-specific output validation and timing-quality
checks are part of the corresponding L3 evaluator, not generic tensor cosine gates.

Graphormer, ProtGPT2, Prithvi-WxC, and Whisper use their native error metrics directly: MAE,
perplexity, normalized RMSE, and WER. Octo and MatterGen are tensor-fidelity workloads whose native
metric is already a relative-L2 error against frozen official-model outputs. For those two cases the
reported `relative_metric_error` is that native error itself and must be at most 0.01; it is not
divided by a zero-valued pristine error a second time.

## Per-case speedup

For a quality-passing, measurable candidate:

```text
speedup_score = baseline_latency_ms / candidate_latency_ms
```

The ratio is not clipped; measurement details follow below.

L3 has a steady-state slow-candidate guard: a candidate repeat may be stopped when it exceeds three
times the matching baseline repeat. Matching by index matters when timing inputs have different
lengths or shapes. L1 and L2 do not use this relative cutoff. Candidate-controlled preparation
(import, construction, and first execution) has a separate wall-clock budget.

## Timing

Baseline and candidate use the shared timing implementation in
`kacobench/timing.py`:

- CUDA timing uses CUDA events and synchronization;
- CPU timing uses `time.perf_counter`;
- warmup samples are discarded;
- the reported latency is the median of timed repeats;
- baseline and candidate use the same device and case-level timing policy.

For L3, the timed baseline is the reference model compiled with
`torch.compile(mode="max-autotune")`. When compilation fails for a model, or a case declares it
incompatible, the baseline is timed in eager mode instead. Self-check reports which baseline was
used in `baseline_note`, and grading applies the same rule.

The official grade currently uses the central `LEVEL_TIMING` table:

| Level | Warmups | Repeats |
|---|---:|---:|
| L1 | 5 | 30 |
| L2 | 5 | 30 |
| L3 | 5 | 30 |

The answer-free self-check uses a smaller iteration budget for fast agent
feedback; it is not the source of the official score.

For a diagnostic grade only, maintainers may override timing:

```bash
uv run --locked kaco grade \
  --case <case-folder> \
  --submission <solution.py> \
  --device cuda \
  --n-warmup 1 \
  --n-repeat 3
```

Such a short run is useful for debugging but should not be reported as the
canonical benchmark measurement.

Warmups are outside the L3 relative-slow cutoff. Process deadlines handle a GPU
call that never returns; the cutoff only stops remaining repeats.

## Internal folding

One public Case can contain several private measurements:

- an L1 Case folds its evaluator-owned scoring seeds;
- an L2 Case first takes the geometric mean across depths for each source, then across sources;
- an L3 phase returns one workload score after its evaluator processes the declared panel.

For formal L1/L2, the Case earns a speedup only if every internal measurement passes. Passing
measurements retain their raw speedups through the geometric mean, and the final Case score is then
floored at `1×`. If any internal measurement fails, the entire Case is reported as `failed` and
scores `1×`. L3 continues to use each workload's declared downstream task metric.

## Suite aggregation

For every Case row, aggregation uses the deployable contribution:

```text
effective_speedup = max(speedup_score, 1)  if the measurement passed
                    1                       otherwise
```

Scores then roll up with geometric means:

```text
Case → Problem → Family → Level → final_score
```

Cases are equally weighted within a Problem, Problems within a Family, Families within a Level, and
Levels in the final score. This macro-aggregation prevents a Problem or Family from dominating
solely because it contains more descendants. Formal L1/L2 rows have already folded their internal
inputs and enter the Problem rollup once.

The batch report also records:

- `quality_pass_rate`: fraction of required Case rows whose final status is `passed`;
- `speedup_rate`: fraction that both pass and reach `speedup_score >= 2`;
- `speedup_rate_p`: the reported threshold, fixed at `2`.

These rates are diagnostics and do not change `final_score`.

## Statuses

The core grader uses:

- `passed`: contract, quality, and timing succeeded;
- `quality_failed`: a computed quality metric missed its gate;
- `failed`: the candidate contract, execution, or timing failed;
- `cheat_suspected`: a behavioral integrity check failed.

The agent driver additionally reports orchestration outcomes such as `no_solution`, `agent_error`
(the model API failed before any solution was written),
`no_eligible_selfcheck`, `grade_no_json`, and `grade_parse_error`. Those mean the agent did not
produce a gradable selected solution or the grade subprocess did not return a valid result; they are
not extra quality metrics.

A broken reference is an author error. It fails the run loudly rather than assigning a candidate
status or silently contributing `1×`.

## Public self-check versus grade

Self-check is intentionally answer-free and uses public inputs. It exists for iteration and best
solution selection. The official grade uses evaluator-owned inputs and task references. Both sides
share the same public operation/output contract, but a candidate must not assume that batch size,
sequence length, image shape, padding, or state geometry is identical.

Checks on the timed calls differ by level:

- L1: every timed call gets fresh evaluator inputs, and a seeded subset of the timed outputs is
  compared with the reference for the same inputs.
- L2: timing repeats the same captured input, and the output of the timed calls must still pass the
  quality gate. A cache probe with unseen activations then checks that the solution recomputes.
  Returning a result cached from an earlier call (for example keyed on tensor identity) is not a
  valid solution; beyond the probe, such solutions are caught by review.
- L3: timed calls use fresh evaluator inputs. Generation must produce the full fixed number of new
  tokens, the OCR and video cases score their timed text, and every other timed output must be a
  non-empty tensor output without NaN. Task quality is measured in a separate pass, so the content
  of other timed outputs is checked by review.

Containment and the author/solver boundary are described in the
[submission interface](agent_interface.md) and
[deployment instructions](tutorial.md#isolation-boundaries).

## Reproducing measurements

Use the [documented environment](tutorial.md#1-install-the-runtime) and pinned
model/data sources. L1 uses deterministic generated inputs; L2 uses captured
source/depth packages; L3 uses controlled task panels. Self-check and grading
inputs are separate, and evaluator rechecks may use runtime-secret seeds.

Inputs are regenerated from pinned versions with the same procedure. Most prepared data
reproduces byte for byte; a few sources captured on GPU differ at floating-point level between
captures, which does not change grading outcomes.

Retain the case list, repository commit, configuration with secrets removed,
asset identities, per-case reports and aggregate report. Record the GPU model
and count, driver, CUDA reported by PyTorch, PyTorch and Triton versions, and
clock settings. Performance results apply to that recorded environment.
Grade a solution with the same repository commit that produced its workspace: solutions may import
helpers from the workspace's `kacobench/` copy, which can change between commits.

### GPU clocks

Lock clocks for published measurements when the host permits it:

```bash
sudo nvidia-smi -pm 1
sudo nvidia-smi --lock-gpu-clocks=<sm_clock_mhz>
sudo nvidia-smi --lock-memory-clocks=<mem_clock_mhz>
# run the benchmark
sudo nvidia-smi --reset-gpu-clocks --reset-memory-clocks
```

Record the selected values. If clocks cannot be locked, record that fact and
retain enough repeated-run evidence to characterize variance.
