# cross_attention_decoder_layer / batched_decode

**Level** L2 · **Family** composite_blocks · **Operation** `cross_attention_decoder_block_delta`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`cross_attention_decoder_block_delta_reference` (generator `toy_cross_attention_decoder_block`).

## Operation
Run the SeamlessM4T v2 decoder subpath after self-attention: biased LayerNorm,
biased and explicitly scaled cross-attention over initialized fixed encoder K/V,
residual add, then biased LayerNorm and biased ReLU FFN with a second residual add.
Return the complete subpath delta relative to its input. Encoder K/V initialization
and the growing self-attention cache are outside the timed boundary.

## Shapes / parameters
`hidden_size=1024`, `intermediate_size=8192`, `heads=16`, `batch_size=1`, `query_len=1`, `memory_len=162`

- **Reference dtype:** `fp32`
- **Input class:** final-L3 source package with `shallow/middle/deep` scoring inputs.
- **Parameter provenance:** `facebook/seamless-m4t-v2-large` at the frozen A3 revision; the selected decode position is the first single-token call after fixed cross-attention K/V initialization.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
