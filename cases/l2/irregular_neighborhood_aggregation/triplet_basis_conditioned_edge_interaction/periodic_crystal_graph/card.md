# triplet_basis_conditioned_edge_interaction / periodic_crystal_graph

**Level** L2 · **Family** irregular_neighborhood_aggregation · **Operation** `triplet_basis_conditioned_edge_interaction`

Formal input is a panel-v1 package captured from MatterGen C2 iteration 900.
The deterministic proxy remains ABI-debug input only and cannot enter scoring.

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_structural_reference` (generator `frozen_structural`).

## Operation
Execute the complete checkpoint `TripletInteraction` boundary: edge transform,
radial modulation and scaling, down projection, indexed triplet packing,
efficient circular-basis bilinear interaction, checkpoint scaling, two directed
up projections, symmetric edge swap, and the final `1/sqrt(2)` merge. Radial and
circular bases are inputs computed upstream from the same crystal geometry.

## Public ABI proxy
The public self-check uses deterministic synthetic edge, basis and index tensors.
Formal scoring uses the private shallow/middle/deep iteration-900 panel inputs
and does not use a seed.

- **Reference dtype:** `fp32`
- **Input class:** one real MatterGen forward state per source package.
- **Parameter provenance:** MatterGen `gemnet.int_blocks.{0,2,3}.trip_interaction`
  checkpoint weights and scale factors; all indexed tensors and bases come from
  one legal C2 denoiser trajectory.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
