# pyramid_pooling_fusion / compact_multiscale

**Level** L2 · **Family** composite_blocks · **Operation** `pyramid_pooling_fusion`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_structural_reference` (generator `frozen_structural`).

## Operation
Adaptive-pool one feature map at several scales, apply the UPerHead branch Conv-Norm-ReLU modules, resize and concatenate, then apply the spatial fusion Conv-Norm-ReLU module.

## Shapes / parameters
`hidden_size=16`, `batch_size=2`, `channels=16`, `out_channels=8`, `height=12`, `width=12`, `levels=(1,2,3,6)`

- **Reference dtype:** `bf16`
- **Input class:** random — generated deterministically from `seed`.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
