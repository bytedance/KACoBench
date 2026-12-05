# weight_standardized_conv_groupnorm_relu / compact_stem

**Level** L2 · **Family** regular_neighborhood_mixing · **Operation** `weight_standardized_conv_groupnorm_relu`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_structural_reference` (generator `frozen_structural`).

## Operation
Standardize the raw checkpoint kernel inside the timed closure using Octo's
`(kernel - mean) / (std + 1e-5)` rule, then execute biased stride-2 Conv2d, GroupNorm
(`eps=1e-6`) and ReLU.

## Shapes / parameters
`hidden_size=8`, `batch_size=2`, `channels=8`, `out_channels=16`, `height=12`, `width=12`, `num_groups=4`

- **Reference dtype:** `fp32`
- **Input class:** random — generated deterministically from `seed`.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
