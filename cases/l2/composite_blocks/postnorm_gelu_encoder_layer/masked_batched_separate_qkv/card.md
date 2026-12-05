# postnorm_gelu_encoder_layer / masked_batched_separate_qkv

**Level** L2 · **Family** composite_blocks · **Operation** `postnorm_gelu_encoder_layer_separate_qkv_all_bias`

## Frozen computation contract

separate biased Q/K/V, padding-mask-aware bidirectional attention, exact-GELU FFN, two post-norm residual branches

Formal sources: T6. Eligible-module identity, real workload geometry, the complete frozen L3 phase precision context, and the shallow/middle/deep scoring inputs within each selected source package must come from the private panel manifest.

## Current input status

`MATERIALIZATION_REQUIRED`. The deterministic compact input is a public ABI proxy only; it is not a formal scoring input or GPU baseline input. Its mask profile preserves the discrete projection/mask contract without claiming checkpoint geometry.

## Scoring

The standard quality gate applies only after formal materialized inputs are bound.
