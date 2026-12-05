# headwise_state_mixer_decode / single_token_state_update

**Level** L2 · **Family** persistent_state_update · **Operation** `mamba2_mixer_decode`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_persistent_state_reference` (generator `frozen_persistent_state`).

## Operation
Single-token projected persistent-state mixer that reads and updates explicit convolution and recurrent state; excludes residual add and returns updated states.

- **Reference dtype:** `bf16`
- **Formal input:** one generated token plus convolution/SSD states obtained by
  replaying the same real HotpotQA prefix through the frozen checkpoint.
- **Boundary:** the exact Granite Mamba-2 mixer branch before residual add;
  updated K-wide convolution state and headwise recurrent state are observable
  outputs. Geometry comes only from the private package manifest.
- **Public proxy:** compact deterministic ABI/self-check input only.
- **Parameter provenance:** exact frozen Granite 4 H-350M checkpoint tensors.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
