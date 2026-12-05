# prenorm_gelu_encoder_layer / fused_qkv_bias_aware

**Level** L2 · **Family** composite_blocks · **Operation** `prenorm_gelu_encoder_layer_fused_qkv_bias_aware`

## Frozen computation contract

complete pre-norm encoder layer with fused biased QKV, global attention, exact-GELU FFN and two residual branches

Formal sources: H1. Eligible-module identity, real workload geometry, the complete frozen L3 phase precision context, and the shallow/middle/deep scoring inputs within each selected source package must come from the private panel manifest.

## Current input status

`MATERIALIZATION_REQUIRED`. The deterministic compact input is a public ABI proxy only; it is not a formal scoring input or GPU baseline input. Its mask profile preserves the discrete projection/mask contract without claiming checkpoint geometry.

## Scoring

The standard quality gate applies only after formal materialized inputs are bound.
