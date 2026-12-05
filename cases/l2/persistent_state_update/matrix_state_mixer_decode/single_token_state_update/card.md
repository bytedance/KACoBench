# matrix_state_mixer_decode / single_token_state_update

**Level** L2 · **Family** persistent_state_update · **Operation** `gated_delta_mixer_decode`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_persistent_state_reference` (generator `frozen_persistent_state`).

## Operation
Single-token projected persistent-state mixer that reads and updates explicit convolution and recurrent state; excludes residual add and returns updated states.

- **Reference dtype:** `bf16`
- **Formal input:** one Qwen3.5 source package containing shallow/middle/deep
  single-token IFEval decode scoring inputs from the same frozen trajectory.
- **Eligible layers:** ranks `0 / 9 / 17`, mapping to model layers
  `0 / 12 / 22` within the 18-layer Gated DeltaNet subset.
- **State provenance:** prior convolution and matrix state come from replaying
  the same real 64-token prefix as the current hidden activation.
- **Geometry authority:** weights, activations and states recorded by depth role
  in the private panel manifest.
- **Public handoff:** deterministic ABI proxy only; it is not formally scored.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
