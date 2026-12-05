# split_transform_merge_block / twelve_bottleneck_stage

**Level** L2 · **Family** composite_blocks · **Operation** `split_transform_merge_block`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_structural_reference` (generator `frozen_structural`).

## Operation
Split into transformed and bypass branches, execute twelve independently
parameterized residual Conv-BN-SiLU bottlenecks, concatenate, and merge-project.
Every convolution keeps its own explicit inference BatchNorm and SiLU.

## Shapes / parameters
`channels=24`, `height=8`, `width=8`, `bottleneck_count=12`, `bottleneck_shortcut=true`

- **Reference dtype:** `bf16`
- **Input class:** random — generated deterministically from `seed`.
- **Parameter provenance:** YOLOX-X deep CSP stage at compact geometry.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.

## V2 formal materialized source

real CSPLayer input through two Conv-BN-SiLU branches, the checkpoint-native residual bottleneck sequence, concatenation and final Conv-BN-SiLU merge. Formal instances preserve exact checkpoint geometry and complete frozen L3 phase FP32 precision context; the compact public proxy is ABI-only.
