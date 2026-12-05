# cross_attention_fixed_kv_reuse / encoder_memory

**Level** L2 · **Family** pairwise_interaction · **Operation** `cross_attention_fixed_kv_reuse`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_pairwise_reference` (generator `frozen_pairwise`).

## Operation
Normalize and project decoder queries, attend to fixed prepared encoder K/V reused across decode steps, and output-project; encoder K/V are read-only rather than a growing self cache.

## Shapes / parameters
`hidden_size=64`, `heads=4`, `head_dim=16`, `seq_len=4`, `kv_len=13`, `batch_size=2`

- **Reference dtype:** `bf16`
- **Input class:** random — generated deterministically from `seed`.
- **Parameter provenance:** Whisper decoder cross-attention reuses fixed encoder K/V and is distinct from a growing self-attention cache.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
