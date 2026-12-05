# two_stage_stride2_feature_compression / compact_grid

**Level** L2 · **Family** regular_neighborhood_mixing · **Operation** `two_stage_stride2_feature_compression`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_structural_reference` (generator `frozen_structural`).

## Operation
Apply two consecutive learned stride-2 convolutions while preserving the intermediate feature dependency.

## Shapes / parameters
`hidden_size=8`, `intermediate_size=16`, `batch_size=2`, `channels=8`, `out_channels=24`, `height=16`, `width=16`

- **Reference dtype:** `bf16`
- **Input class:** random — generated deterministically from `seed`.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
