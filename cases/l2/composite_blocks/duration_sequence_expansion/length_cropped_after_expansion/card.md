# duration_sequence_expansion / length_cropped_after_expansion

**Level** L2 · **Family** composite_blocks · **Operation** `duration_sequence_expansion`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_structural_reference` (generator `frozen_structural`).

## Operation
Run two Conv1d-ReLU-LayerNorm predictor stages and a scalar projection, expand
all source positions using `round(expm1(log_duration))` with a minimum-only
clamp, then crop each expanded
row to the valid length derived from source padding metadata.

The generated inputs use right-contiguous padding. This policy has the same
scored output semantics as `masked_zero_duration`, but materializes repeats for
the padded suffix before cropping them away. It is an
execution-policy/performance-path variant, not a distinct output function.

## Shapes / parameters
`hidden_size=32`, `seq_len=12`, `batch_size=2`, `padding_policy=length_cropped_after_expansion`

- **Reference dtype:** `fp32`
- **Input class:** random — generated deterministically from `seed`.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`.
