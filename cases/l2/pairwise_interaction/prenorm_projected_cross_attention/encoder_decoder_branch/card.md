# prenorm_projected_cross_attention / encoder_decoder_branch

**Level** L2 · **Family** pairwise_interaction · **Operation** `prenorm_projected_cross_attention`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_pairwise_reference` (generator `frozen_pairwise`).

## Operation
Apply biased LayerNorm to raw decoder hidden states, use biased Q/K/V projections,
perform explicitly scaled full cross-attention over encoder memory, then apply the
biased output projection. Return the branch update before residual add.

## Shapes / parameters
`hidden_size=1024`, `heads=16`, `head_dim=64`, `seq_len=2`, `kv_len=162`, `batch_size=1`

- **Reference dtype:** `fp32`
- **Input class:** random — generated deterministically from `seed`.
- **Parameter provenance:** SeamlessM4T v2 A3 text-decoder layers selected at shallow/middle/deep depth.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
