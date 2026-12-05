# channelwise_state_scan / input_dependent_channel_scan

**Level** L2 · **Family** persistent_state_update · **Operation** `channelwise_state_scan`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_persistent_state_reference` (generator `frozen_persistent_state`).

## Operation
Mamba-1 per-channel selective SSM with input-dependent dt/B/C, fixed A and D skip, z gate; returns output and final recurrent state.

- **Reference dtype:** `bf16`
- **Formal input:** one T1-2 source package containing shallow/middle/deep
  scoring inputs at eligible native Mamba-1 layers 0, 32 and 63, captured from
  the same frozen PIQA workload trajectory. Geometry comes only from the
  private panel manifest.
- **Captured boundary:** prepared per-channel `x/dt/z`, input-dependent shared
  `B/C`, fixed `A/D/dt_bias`, an explicit zero initial state and the final
  recurrent state. Low-rank `dt` projection, convolution and output projection
  are outside this mechanism-core case.
- **Public proxy:** compact deterministic ABI/self-check input only; it is not a
  formal baseline or scoring input.
- **Parameter provenance:** exact `state-spaces/mamba-2.8b` revision tensors;
  despite the checkpoint name this is the original Mamba-1 architecture.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
