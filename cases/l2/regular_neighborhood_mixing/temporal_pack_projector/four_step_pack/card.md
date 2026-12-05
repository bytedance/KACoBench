# temporal_pack_projector / four_step_pack

**Level** L2 · **Family** regular_neighborhood_mixing · **Operation** `temporal_pack_projector`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_structural_reference` (generator `frozen_structural`).

## Operation
Pack four adjacent temporal tokens into channels, then apply bias-free Linear, GELU, and bias-free Linear; this is a projector contract, not a multimodal family.

## Shapes / parameters
`out_features=32`, `hidden_size=24`, `seq_len=16`, `batch_size=2`, `kernel_size=4`

- **Reference dtype:** `bf16`
- **Input class:** random — generated deterministically from `seed`.
- **Parameter provenance:** Voxtral temporal pack projector; adjacent temporal steps are packed before the learned projection.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
