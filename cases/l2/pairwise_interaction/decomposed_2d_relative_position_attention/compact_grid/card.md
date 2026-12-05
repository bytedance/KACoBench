# decomposed_2d_relative_position_attention / compact_grid

**Level** L2 · **Family** pairwise_interaction · **Operation** `decomposed_2d_relative_position_attention`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_pairwise_reference` (generator `frozen_pairwise`).

## Operation
Global projected 2D attention whose score contains query-dependent decomposed height and width relative-position terms before softmax. The sibling windowed variant exercises the same logical score equation after pad/partition and before reverse/unpad.

## Shapes / parameters
`hidden_size=32`, `heads=4`, `head_dim=8`, `batch_size=2`, `height=4`, `width=4`

- **Reference dtype:** `bf16`
- **Input class:** random — generated deterministically from `seed`.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
