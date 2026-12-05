# radial_edge_modulated_neighbor_sum / periodic_crystal_graph

**Level** L2 · **Family** irregular_neighborhood_aggregation · **Operation** `radial_edge_modulated_neighbor_sum`

Formal input is a panel-v1 package captured from MatterGen C2 iteration 900.
The deterministic proxy remains ABI-debug input only and cannot enter scoring.

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_structural_reference` (generator `frozen_structural`).

## Operation
Apply the checkpoint AtomUpdate radial projection to the supplied radial basis,
multiply the result with the same-forward edge messages, scatter-sum by target
atom, and apply the checkpoint sum scale. The boundary stops before the
AtomUpdate MLP and residual processing.

## Public ABI proxy
The public self-check uses deterministic synthetic edge/radial tensors. Formal
scoring uses the private shallow/middle/deep iteration-900 panel inputs and does
not use a seed.

- **Reference dtype:** `fp32`
- **Input class:** one real MatterGen forward state per source package.
- **Parameter provenance:** MatterGen `gemnet.int_blocks.{0,2,3}.atom_update`
  checkpoint radial projection and scale factor; inputs come from one legal C2
  denoiser trajectory.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
