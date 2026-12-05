# L2 formal-input materialization CLI

After [environment setup](tutorial.md#1-install-the-runtime) and
`prepare_assets.sh`, run on the GPU machine:

```sh
./scripts/prepare_l2_inputs.sh /path/to/kaco-assets
```

This captures and validates model weights and activations for two purposes, sequentially:

1. `grader` writes to `<asset-root>/materialized_l2`.
2. `self_check` writes to `<asset-root>/materialized_l2_self_check`.

The default covers all 122 package IDs for each purpose. Use the same resource
root as `prepare_assets.sh`; weights are reused without separate downloads.

```sh
# Show both preflight reports without generating inputs; inspect READY/BLOCKED statuses.
./scripts/prepare_l2_inputs.sh /path/to/kaco-assets --dry-run

# Try one source on a selected GPU before preparing everything.
./scripts/prepare_l2_inputs.sh /path/to/kaco-assets --source R1 --device cuda:0
```

`--source` and `--package` are repeatable and apply to both purposes. A filtered
run prepares only that selection. The shell entry fixes output paths and purposes.
`--dry-run` prints preflight reports; exit code 0 means the reports were generated,
not that resources are ready or capture succeeded.

If either stage fails, the command stops with that stage's exit code. Fix the
reported problem and rerun; complete packages are reused, including grader
packages after a failed self-check stage. Each output directory stores its run
report under `.kaco/`.

For an individual purpose or custom output location, invoke the internal driver
from the repository root. It defaults to grader inputs; add
`--panel-purpose self_check` for public inputs:

```sh
PYTHONNOUSERSITE=1 .venv/bin/python scripts/l2_inputs/prepare_inputs.py \
  --asset-root /path/to/l2-assets \
  --cache-root /path/to/kaco-assets \
  --device cuda:0
```

The driver selects the required environment automatically; no manual activation
or per-model interpreter configuration is needed.

## Grader and self-check assets

A source package is one model/source capture contributing inputs to a case.
Grader packages contain distinct shallow/middle/deep inputs selected from eligible
ranks `{0, floor(N/2), N-1}`. Self-check packages contain one input captured at
eligible rank 1 (the second eligible module, using zero-based ranks);
a structure with only one eligible module uses
rank 0 instead. The source adapter stays on the same frozen checkpoint,
workload, phase and precision context, but selects the next legal deterministic
workload row after the grader row when the frozen input leaf exposes another
legal row. A source with only one legal row may reuse that row, but it still
captures a different module boundary and never reuses a grader activation or
synthesizes a profile.

MatterGen uses its independently authored real-sampler iteration 300 for
self-check; grader materialization remains on iteration 900. This also separates
the sole topology boundary, for which no alternate eligible module exists.
Grader and self-check assets live in separate roots and carry a `panel_purpose`
manifest field. The solver-workspace builder loads the self-check packages when
preparing a formal L2 workspace; it reports missing packages and does not
substitute grader inputs. Prepare these assets before starting L2 agent runs.

## Asset resolution

The internal driver's `--cache-root` points to the prepared
[resource layout](prepare_assets.md#resource-layout). `--asset-root` selects its
L2 output directory. Active cases determine which packages are prepared;
users do not maintain a separate source configuration.
Qwen3.5 uses the 60-row IFEval prefix declared by its L3 cases.

## Qwen-1.8B workload selection

The six `decoder_layer_{prefill,decode}` short/medium/long variants use the
following CNN/DailyMail selection rules.

### Population

- Exact checkpoint tokenizer: `Qwen/Qwen-1_8B` at revision
  `fa6e214ccbbc6a55235c26ef406355b6bfdf5eed`.
- Exact input-only leaf: all 512 rows of
  `cnndm_3_0_0_summarization/scoring_inputs.jsonl`.
- Prompt template: the frozen `cnndm_instruction_v1` template used by L3.
- No summary reference, score, generated target or evaluator label is read.
- No padding or truncation is introduced for class assignment. A prompt whose
  token count plus the frozen 256-token generation budget exceeds the 8192
  checkpoint context limit is a workload conflict and fails closed.

### Deterministic partition and sampling

1. Tokenize every prompt with the exact frozen L3 tokenizer call, including its
   default special-token policy; do not substitute a materializer-only override.
2. Sort all rows by `(token_count, input_row_index)`.
3. Split the ordered population into three contiguous empirical-rank buckets.
   Remainder rows are assigned from short to long, so 512 becomes
   `171 / 171 / 170`.
4. Within each bucket of size `n`, select ranks
   `floor(j*(n-1)/4)` for `j=1,2,3`. These are fixed lower/middle/upper
   within-bucket observations, not citation-weighted or hand-picked examples.

Formal panels use the middle selected observation in each bucket; self-check
panels use the upper selected observation. Prefill and decode share that prompt.
Prefill uses its full token count. Decode captures the first cached step after
prefill, with the first greedy-generated token as input.

The generated package manifests record the actual tensor shapes and the model
source. Public proxy lengths 16/64/128 exercise the ABI only; materialized
packages carry the source-derived geometries.

## Precision

Materialized inputs retain the selected model execution's tensor dtypes and
autocast settings. Floating-point tensors may be FP16, BF16 or FP32; integer and
boolean tensors retain their semantic types. Mixed precision is supported. The
compact public proxy does not determine formal-input precision.
The package manifest records this context, and the loader checks it against the
saved tensors rather than silently converting them. OPT-125M captures FP16 inputs;
other source-specific settings are defined by their preparation scripts.

## Resume and integrity policy

Reuse requires matching package identity and purpose, plus readable tensors with
the expected names, shapes and dtypes. It does not require a past run report or
recompute stored hashes. Existing incomplete or incompatible packages are reported
and left untouched. Readable symlinks are accepted; missing or broken targets fail.

Both purposes check input/reference alignment, compare the extracted operation
with the model's captured output, and check saved tensors before publishing.
Incompatible tensor contracts or numerical parity failures stop preparation.
