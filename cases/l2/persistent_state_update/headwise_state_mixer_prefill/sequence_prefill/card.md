# headwise_state_mixer_prefill / sequence_prefill

**Level** L2 · **Family** persistent_state_update · **Operation** `mamba2_mixer_prefill`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_persistent_state_reference` (generator `frozen_persistent_state`).

## Operation
Projected persistent-state mixer over a full sequence, including input norm, causal depthwise convolution, recurrence/gating and output projection; excludes residual add and returns final states.

- **Reference dtype:** `bf16`
- **Formal input:** complete real HotpotQA prefill activations at selected shallow,
  middle and deep eligible Granite Mamba layers. Geometry comes only from the
  private tensor package and manifest.
- **Boundary:** input RMSNorm, checkpoint in-projection, causal depthwise x/B/C
  convolution with bias, grouped chunked SSD, D skip, gate-then-RMSNorm and
  output projection; residual addition is excluded. Final convolution and SSD
  states are scored outputs.
- **Public proxy:** compact deterministic ABI/self-check input only.
- **Parameter provenance:** exact frozen Granite 4 H-350M checkpoint tensors.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
