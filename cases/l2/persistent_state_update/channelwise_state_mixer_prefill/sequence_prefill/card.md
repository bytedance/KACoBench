# channelwise_state_mixer_prefill / sequence_prefill

**Level** L2 · **Family** persistent_state_update · **Operation** `mamba1_mixer_prefill`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_persistent_state_reference` (generator `frozen_persistent_state`).

## Operation
Projected persistent-state mixer over a full sequence, including input norm, causal depthwise convolution, recurrence/gating and output projection; excludes residual add and returns final states.

- **Reference dtype:** `bf16`
- **Formal input:** one T1-2 source package containing shallow/middle/deep
  worker-sequence scoring inputs at eligible native Mamba-1 layers 0, 32 and
  63, captured from the same frozen PIQA trajectory. Geometry comes only from
  the private panel manifest.
- **Boundary:** residual stream before RMSNorm, full `expand=2` in-projection,
  biased K-wide causal depthwise convolution, checkpoint low-rank `dt`
  projection, input-dependent shared `B/C`, selective recurrence with `D` skip
  and `z` gate, and output projection. Residual addition is excluded; final
  convolution and recurrent states are scored outputs.
- **Public proxy:** compact deterministic ABI/self-check input only.
- **Parameter provenance:** complete, unsliced tensors from the exact frozen
  `state-spaces/mamba-2.8b` revision.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
