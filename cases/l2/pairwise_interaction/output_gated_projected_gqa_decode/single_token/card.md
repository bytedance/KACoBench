# output_gated_projected_gqa_decode / single_token

**Level** L2 · **Family** pairwise_interaction · **Operation** `output_gated_projected_gqa_decode`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_pairwise_reference` (generator `frozen_pairwise`).

## Operation
Stateful single-token counterpart of the Q/K-normalized, partial-RoPE,
output-gated projected GQA module; returns the branch update and appended K/V.

- **Reference dtype:** `bf16`
- **Formal input:** one Qwen3.5 source package containing shallow/middle/deep
  IFEval decode scoring inputs from the same frozen trajectory.
- **Eligible layers:** ranks `0 / 3 / 5`, mapping to model layers
  `3 / 15 / 23` within the six-layer full-attention subset.
- **Cache provenance:** prior K/V come from replaying the same real 64-token
  prefix as the current hidden activation.
- **Geometry authority:** materialized weights, activations, K/V and RoPE
  manifests; shapes are not duplicated in this card.
- **Public handoff:** deterministic ABI proxy only; it is not formally scored.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
