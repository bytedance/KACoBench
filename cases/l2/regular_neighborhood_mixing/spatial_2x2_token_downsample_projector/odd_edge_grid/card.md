# spatial_2x2_token_downsample_projector / odd_edge_grid

**Level** L2 · **Family** regular_neighborhood_mixing · **Operation** `spatial_2x2_token_downsample_projector`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_structural_reference` (generator `frozen_structural`).

## Operation
Restore a 2D token grid, pad odd edges, pack each 2x2 neighborhood into
channels, normalize, and apply the checkpoint's two biased Linear layers with
an intermediate GELU.

## Shapes / parameters
`out_features=32`, `hidden_size=16`, `intermediate_size=64`, `batch_size=2`, `height=5`, `width=6`

- **Reference dtype:** `fp16`, matching the final LongVILA video-generation
  phase.
- **Input class:** random — generated deterministically from `seed`.
- **Formal input:** one real frame-token grid captured at the sole
  `mm_projector.layers` invocation in one final MSR-VTT generation; the public
  random input is ABI/self-check only.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
