# prenorm_bidirectional_mha / separate_qkv_key_bias_free

**Level** L2 · **Family** pairwise_interaction · **Operation** `prenorm_bidirectional_mha_separate_qkv_key_bias_free`

## Frozen computation contract

biased pre-LayerNorm, separate Q/V-biased and K-bias-free projections, global bidirectional attention, biased output projection

Formal sources: A1. Eligible-module identity, real workload geometry, the complete frozen L3 phase precision context, and the shallow/middle/deep scoring inputs within each selected source package must come from the private panel manifest.

## Current input status

`MATERIALIZATION_REQUIRED`. The deterministic compact input is a public ABI proxy only; it is not a formal scoring input or GPU baseline input. Its mask profile preserves the discrete projection/mask contract without claiming checkpoint geometry.

## Scoring

The standard quality gate applies only after formal materialized inputs are bound.
