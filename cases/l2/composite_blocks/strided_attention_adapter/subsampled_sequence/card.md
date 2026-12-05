# strided_attention_adapter / subsampled_sequence

**Level** L2 · **Family** composite_blocks · **Operation** `strided_attention_adapter`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_structural_reference` (generator `frozen_structural`).

## Operation
Two distinct SeamlessM4T v2 kernel-8/stride-8 Conv-GLU branches preserve residual and attention inputs, synchronously update the padding mask, then run bidirectional attention and ReLU FFN on the subsampled sequence; the updated mask is scored.

## Shapes / parameters
`hidden_size=32`, `heads=4`, `seq_len=32`, `batch_size=2`, `kernel_size=8`, `stride=8`

- **Reference dtype:** `bf16`
- **Input class:** random — generated deterministically from `seed`.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
