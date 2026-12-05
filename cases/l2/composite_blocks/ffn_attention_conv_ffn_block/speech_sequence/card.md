# ffn_attention_conv_ffn_block / speech_sequence

**Level** L2 · **Family** composite_blocks · **Operation** `ffn_attention_conv_ffn_block`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_structural_reference` (generator `frozen_structural`).

## Operation
Macaron FFN, bidirectional self-attention, and the SeamlessM4T v2 convolution branch (GLU, entirely left-padded causal depthwise Conv1d, post-convolution LayerNorm, SiLU and pointwise projection), followed by the second FFN and residual paths.

## Shapes / parameters
`hidden_size=32`, `intermediate_size=64`, `heads=4`, `seq_len=40`, `batch_size=2`, `kernel_size=31`

- **Reference dtype:** `bf16`
- **Input class:** random — generated deterministically from `seed`.
- **Parameter provenance:** SeamlessM4T v2 Conformer encoder block at compact geometry; ordinary attention remains generic.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
