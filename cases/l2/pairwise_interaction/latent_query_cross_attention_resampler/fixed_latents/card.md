# latent_query_cross_attention_resampler / fixed_latents

**Level** L2 · **Family** pairwise_interaction · **Operation** `latent_query_cross_attention_resampler`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_pairwise_reference` (generator `frozen_pairwise`).

## Operation
Project learned latent queries against K/V formed by concatenating projected
vision tokens with those same latents. The pinned Kosmos-2 SDPA runtime applies
causal visibility without an explicit mask; this unusual visibility rule is part
of the frozen contract. The module contains no query/source LayerNorm.

## Shapes / parameters
`hidden_size=32`, `heads=4`, `head_dim=8`, `q_len=8`, `kv_len=24`, `batch_size=2`

- **Reference dtype:** `fp32`
- **Input class:** random — generated deterministically from `seed`.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
