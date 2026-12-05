# projected_qknorm_gqa_decode / single_token_normalized_heads

**Level** L2 · **Family** pairwise_interaction · **Operation** `projected_qknorm_gqa_decode`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_pairwise_reference` (generator `frozen_pairwise`).

## Operation
Apply the raw-input Q/K-normalized projected GQA branch to one generated token on a legal prefix
trajectory. Append the current K/V to the supplied prior cache and return the post-output-RMSNorm
branch update together with the updated K/V cache.

## Shapes / parameters
Geometry is read from the private panel manifest. One EXAONE 4 source package
contains shallow/middle/deep scoring inputs at eligible layers 0/15/29 from the
same frozen HumanEval decode trajectory.

- **Reference dtype:** `bf16`
- **Input class:** materialized real forward; the public proxy is ABI-only.
- **Parameter provenance:** `LGAI-EXAONE/EXAONE-4.0-1.2B` revision `3abf281...`.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
