# projected_nope_gqa_prefill / custom_scale_sequence

**Level** L2 · **Family** pairwise_interaction · **Operation** `projected_nope_gqa_prefill`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_pairwise_reference` (generator `frozen_pairwise`).

## Operation
Projected causal GQA prefill with no positional transform and an explicit attention scale.

- **Reference dtype:** `bf16`
- **Formal input:** real full-prompt HotpotQA hidden activations at selected
  eligible Granite attention layers. The private manifest owns geometry.
- **Boundary:** input RMSNorm, bias-free Q/K/V projections, implicit causal NoPE
  GQA with checkpoint scale `0.015625`, and bias-free output projection, ending
  before residual add.
- **Public proxy:** compact deterministic ABI/self-check input only.
- **Parameter provenance:** exact frozen Granite 4 H-350M checkpoint tensors.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
