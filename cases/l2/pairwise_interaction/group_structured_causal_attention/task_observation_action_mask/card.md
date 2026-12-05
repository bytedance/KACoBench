# group_structured_causal_attention / task_observation_action_mask

**Level** L2 · **Family** pairwise_interaction · **Operation** `group_structured_causal_attention`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_pairwise_reference` (generator `frozen_pairwise`).

## Operation
Prepared-QKV attention over an explicit block/grid visibility pattern. This is the attention core only and contains no MLP.

## Shapes / parameters
`hidden_size=64`, `heads=4`, `head_dim=16`, `seq_len=32`, `batch_size=2`, `chunk_size=4`

- **Reference dtype:** `bf16`
- **Input class:** random — generated deterministically from `seed`.
- **Parameter provenance:** Octo active checkpoint legacy blockwise mask with side=left group-boundary behavior; mask semantics, not modality, define this variant.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
