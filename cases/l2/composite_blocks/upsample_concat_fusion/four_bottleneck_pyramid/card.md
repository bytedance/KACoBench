# upsample_concat_fusion / four_bottleneck_pyramid

**Level** L2 · **Family** composite_blocks · **Operation** `upsample_concat_fusion`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_structural_reference` (generator `frozen_structural`).

## Operation
Project and upsample an upper pyramid feature, concatenate a lateral feature,
then execute four independently parameterized shortcut-disabled Conv-BN-SiLU
bottlenecks before the merge projection. Every convolution keeps its own explicit
inference BatchNorm and SiLU.

## Shapes / parameters
`channels=24`, `height=8`, `width=8`, `bottleneck_count=4`, `bottleneck_shortcut=false`

- **Reference dtype:** `bf16`
- **Input class:** random — generated deterministically from `seed`.
- **Parameter provenance:** YOLOX-X PAFPN fusion stage at compact geometry.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.

## V2 formal materialized source

real upper feature through checkpoint-native Conv-BN-SiLU projection, nearest 2x upsample, concatenation with its same-trajectory lateral feature, then the corresponding four-bottleneck shortcut-false CSPLayer; no extra pan_reduce. Formal instances preserve exact checkpoint geometry and complete frozen L3 phase FP32 precision context; the compact public proxy is ABI-only.
