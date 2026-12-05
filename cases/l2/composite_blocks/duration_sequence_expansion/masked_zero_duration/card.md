# duration_sequence_expansion / masked_zero_duration

**Level** L2 · **Family** composite_blocks · **Operation** `duration_sequence_expansion`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_structural_reference` (generator `frozen_structural`).

## Operation
Run two Conv1d-ReLU-LayerNorm predictor stages and a scalar projection, convert
log durations to integer repeats with a minimum-only clamp, set padded source positions to zero
duration before expansion, and score the expanded values, durations and output mask.

The generated inputs use right-contiguous padding. This policy has the same
scored output semantics as `length_cropped_after_expansion`, but removes padded
suffix repeats before expansion. It is an execution-policy/performance-path
variant whose optimization opportunity is dead-work elimination.

## Shapes / parameters
`hidden_size=32`, `seq_len=12`, `batch_size=2`, `padding_policy=masked_zero_duration`

- **Reference dtype:** `fp32`
- **Input class:** random — generated deterministically from `seed`.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`.
