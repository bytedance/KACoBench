# projected_deformable_sampling_module / dynamic_offset_grid

**Level** L2 · **Family** regular_neighborhood_mixing · **Operation** `projected_deformable_sampling_module`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_structural_reference` (generator `frozen_structural`).

## Operation
Run the DCNv3 raw-NHWC-input depthwise-conv, LayerNorm and GELU offset/mask
branch; project sampling values separately; apply the official grouped DCNv3
coordinate, padding and bilinear-sampling equation with raw learned offsets and
per-group softmax masks; then output-project.

## Shapes / parameters
`hidden_size=24`, `batch_size=2`, `channels=24`, `height=12`, `width=12`, `kernel_size=3`, `num_groups=4`

- **Reference dtype:** `fp32`
- **Input class:** random — generated deterministically from `seed`.
- **Formal input:** the selected shallow/middle/deep InternImage-T DCNv3 modules
  from one final ADE20K forward; the public random input is ABI/self-check only.
- **Parameter provenance:** exact checkpoint depthwise, normalization,
  offset/mask, input-projection and output-projection parameters.
- **Group geometry:** encoded by each selected depth's checkpoint mask and
  offset projection shapes and derived inside the operator; it is not a
  package-wide scalar shared across heterogeneous InternImage stages.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
