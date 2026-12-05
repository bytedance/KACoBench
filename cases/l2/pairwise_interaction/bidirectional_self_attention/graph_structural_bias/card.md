# bidirectional_self_attention / graph_structural_bias

**Level** L2 · **Family** pairwise_interaction · **Operation** `bidirectional_self_attention`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_pairwise_reference` (generator `frozen_pairwise`).

## Operation
Prepared-QKV full bidirectional attention: softmax(QK^T/sqrt(D) + additive_bias)V. Projection, normalization, residual, and feed-forward computation are outside this core.

## Shapes / parameters
`hidden_size=64`, `heads=4`, `head_dim=16`, `seq_len=12`, `batch_size=2`

- **Reference dtype:** `bf16`
- **Input class:** random — generated deterministically from `seed`.
- **Parameter provenance:** Graphormer graph-biased bidirectional attention using the same proxy-graph recipe as the structural-bias case.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.

## C1 formal materialized source

same-forward prepared per-head Q/K/V and official graph structural additive bias through global non-causal attention; output is context immediately before out_proj. One C1 source package contains shallow/middle/deep scoring inputs at encoder layers 0/6/11 from the same frozen PCQM4Mv2 graph. The deterministic coherent graph generator is public ABI-only.
