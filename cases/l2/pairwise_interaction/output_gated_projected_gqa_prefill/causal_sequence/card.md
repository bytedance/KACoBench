# output_gated_projected_gqa_prefill / causal_sequence

**Level** L2 · **Family** pairwise_interaction · **Operation** `output_gated_projected_gqa_prefill`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_pairwise_reference` (generator `frozen_pairwise`).

## Operation
Projected GQA prefill with input RMSNorm, packed query-plus-gate projection,
per-head Q/K Norm, checkpoint-defined partial RoPE, an input-dependent sigmoid
output gate, and output projection.

- **Reference dtype:** `bf16`
- **Formal input:** one Qwen3.5 source package containing shallow/middle/deep
  IFEval prefill scoring inputs from the same frozen workload sample.
- **Eligible layers:** ranks `0 / 3 / 5`, mapping to model layers
  `3 / 15 / 23` within the six-layer full-attention subset.
- **Geometry authority:** materialized weights, activations and RoPE tensors;
  the checkpoint rotates 64 of 256 head channels.
- **Public handoff:** deterministic ABI proxy only; it is not formally scored.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
