# matrix_state_update / matrix_memory_sequence

**Level** L2 · **Family** persistent_state_update · **Operation** `matrix_state_update`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_persistent_state_reference` (generator `frozen_persistent_state`).

## Operation
Gated DeltaNet matrix-memory recurrence with decay and prediction-error rank-one updates; returns sequence output and final matrix state.

- **Reference dtype:** `bf16`
- **Formal input:** one Qwen3.5 source package containing shallow/middle/deep
  IFEval prefill scoring inputs from the same frozen workload sample.
- **Eligible layers:** ranks `0 / 9 / 17`, mapping to model layers
  `0 / 12 / 22` within the 18-layer Gated DeltaNet subset.
- **Geometry authority:** the private panel manifest; this card
  does not duplicate shapes.
- **Boundary:** prepared Q/K/V after the checkpoint causal convolution,
  multiplicative `exp(g)` decay, beta, and the effective initial matrix state.
- **Public handoff:** deterministic ABI proxy only; it is not a formal baseline
  or scoring input.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
