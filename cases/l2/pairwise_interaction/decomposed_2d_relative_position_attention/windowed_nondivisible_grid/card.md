# decomposed_2d_relative_position_attention / windowed_nondivisible_grid

**Level** L2 · **Family** pairwise_interaction · **Operation** `decomposed_2d_relative_position_attention`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_pairwise_reference` (generator `frozen_pairwise`).

## Operation
Zero-pad a non-divisible 15x17 token grid to 14x14 windows, partition it, run projected
attention with query-dependent decomposed height/width relative-position score
terms directly inside each window, reverse the windows, and remove padding.
Matching the official DeepSeek-OCR SAM path, padded keys are not masked.

## Shapes / parameters
`height=15`, `width=17`, `window_size=14`, `hidden_size=32`, `heads=4`

- **Reference dtype:** `bf16`
- **Input class:** random — generated deterministically from `seed`.
- **Parameter provenance:** Compact DeepSeek OCR SAM windowed-attention architecture proxy; this is an input variant of the global logical case.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
