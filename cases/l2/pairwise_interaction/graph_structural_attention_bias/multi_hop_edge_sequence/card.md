# graph_structural_attention_bias / multi_hop_edge_sequence

**Level** L2 · **Family** pairwise_interaction · **Operation** `graph_structural_attention_bias`

Formal scoring uses a real PCQM4Mv2 graph, official Graphormer preprocessing
and activations captured from the corresponding real forward. The deterministic
coherent proxy graph is retained only for public ABI debugging and self-check;
it is never used for formal baseline or scoring.

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_pairwise_reference` (generator `frozen_pairwise`).

## Operation
Construct a per-head additive attention bias from all-pairs shortest-path distance, every edge on one deterministic shortest path, hop-position-specific head transforms, and graph-token metadata. Degree centrality belongs to GraphNodeFeature handoff, not this timed module.

## Shapes / parameters
`heads=4`, `seq_len=12`

- **Reference dtype:** `bf16`
- **Input class:** random — generated deterministically from `seed`.
- **Parameter provenance:** Graphormer structure; shortest path and edge sequence are derived from one deterministic proxy graph. Degree centrality is derived from the same graph by the GraphNodeFeature handoff and is excluded from this timed bias module.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.

## C1 formal materialized source

official GraphAttnBias over one frozen PCQM4Mv2 graph: collator-encoded spatial distance, complete multi-hop edge sequence and graph-token virtual distance. The single eligible mechanism forms one shallow scoring input in the C1 source package; no duplicated middle/deep role is created. The deterministic coherent graph generator is public ABI-only.
