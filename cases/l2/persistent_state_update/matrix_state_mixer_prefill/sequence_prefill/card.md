# matrix_state_mixer_prefill / sequence_prefill

**Level** L2 · **Family** persistent_state_update · **Operation** `gated_delta_mixer_prefill`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_persistent_state_reference` (generator `frozen_persistent_state`).

## Operation
Projected persistent-state mixer over a full sequence, including input norm, causal depthwise convolution, recurrence/gating and output projection; excludes residual add and returns final states.

- **Reference dtype:** `bf16`
- **Formal input:** one Qwen3.5 source package containing shallow/middle/deep
  IFEval prefill scoring inputs from the same frozen workload sample.
- **Eligible layers:** ranks `0 / 9 / 17`, mapping to model layers
  `0 / 12 / 22` within the 18-layer Gated DeltaNet subset.
- **Geometry authority:** weights and activations recorded by depth role in the
  private panel manifest.
- **Boundary:** decoder hidden before input RMSNorm through the projected Q/K/V,
  Z/beta/decay branches, exact K-wide causal-convolution state, matrix update,
  gated RMSNorm and output projection; residual add is excluded.
- **Public handoff:** deterministic ABI proxy only; it is not formally scored.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
