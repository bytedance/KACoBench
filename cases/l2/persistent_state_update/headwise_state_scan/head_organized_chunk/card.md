# headwise_state_scan / head_organized_chunk

**Level** L2 · **Family** persistent_state_update · **Operation** `headwise_state_scan`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_persistent_state_reference` (generator `frozen_persistent_state`).

## Operation
Mamba-2/SSD recurrence with state organized by head and head-dimension, grouped B/C and chunk geometry; returns output and final state.

- **Reference dtype:** `bf16`
- **Formal input:** three real HotpotQA prefill captures at each selected eligible
  Granite layer. The private manifest owns all tensor geometry and hashes.
- **Captured boundary:** prepared headwise `x/dt`, grouped `B/C`, fixed `A/D/dt_bias`,
  the effective initial state, and the final SSD state. Gate and projected mixer
  operations are outside this mechanism-core case.
- **Public proxy:** compact deterministic ABI/self-check input only; it is not a
  formal scoring or baseline input.
- **Parameter provenance:** exact frozen Granite 4 H-350M checkpoint tensors.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
