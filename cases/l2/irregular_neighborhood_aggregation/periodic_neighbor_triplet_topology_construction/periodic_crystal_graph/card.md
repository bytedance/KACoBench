# periodic_neighbor_triplet_topology_construction / periodic_crystal_graph

**Level** L2 · **Family** irregular_neighborhood_aggregation · **Operation** `periodic_neighbor_triplet_topology_construction`

Formal input is a panel-v1 package captured from MatterGen C2 iteration 900.
The deterministic proxy remains ABI-debug input only and cannot enter scoring.

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_structural_reference` (generator `frozen_structural`).

## Operation
From current Cartesian coordinates, periodic lattice, and per-crystal atom counts,
execute MatterGen's radius graph, PBC distance/direction computation, symmetric-edge
reordering, swap-index construction, and center-sharing triplet construction. The
nine official outputs are concatenated in their canonical return order into the
single-tensor L2 scoring ABI; no radial or angular basis computation is included.

## Public ABI proxy
The public self-check uses a deterministic 8-atom proxy crystal. Formal scoring
uses the private iteration-900 panel geometry and does not use a seed.

- **Reference dtype:** `fp32`
- **Input class:** one real MatterGen forward state per source package.
- **Parameter provenance:** parameter-free MatterGen `gemnet.generate_interaction_graph`
  using checkpoint geometry scalars (`cutoff`, `max_neighbors`, and
  `max_cell_images_per_dim`).

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
