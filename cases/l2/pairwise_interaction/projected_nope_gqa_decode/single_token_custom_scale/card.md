# projected_nope_gqa_decode / single_token_custom_scale

**Level** L2 · **Family** pairwise_interaction · **Operation** `projected_nope_gqa_decode`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_pairwise_reference` (generator `frozen_pairwise`).

## Operation
Stateful single-token NoPE GQA; returns updated KV cache.

- **Reference dtype:** `bf16`
- **Formal input:** one generated token and prior K/V obtained by replaying the
  same real HotpotQA prefix through the selected Granite attention layer.
- **Boundary:** input RMSNorm, bias-free Q/K/V projections, checkpoint-scale
  NoPE GQA, K/V append and output projection before residual add. Updated K/V
  are observable scored outputs; geometry comes from the private manifest.
- **Public proxy:** compact deterministic ABI/self-check input only.
- **Parameter provenance:** exact frozen Granite 4 H-350M checkpoint tensors.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
