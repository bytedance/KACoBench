# prenorm_gelu_encoder_layer / separate_qkv_all_bias

**Level** L2 · **Family** composite_blocks · **Operation** `prenorm_gelu_encoder_layer_separate_qkv_all_bias`

Official ESM-1v B2 prenorm_gelu_encoder_layer_separate_qkv_all_bias captured from a frozen ProteinGym wild-type forward. One source package contains shallow/middle/deep FP32 scoring inputs at eligible layers 0/16/32. The public proxy is ABI-only.

complete pre-norm encoder layer with separate biased Q/K/V, global attention, exact-GELU FFN and two residual branches

Formal sources: B2. Eligible-module identity, real workload geometry, the complete frozen L3 phase precision context, and the shallow/middle/deep scoring inputs within each selected source package must come from the private panel manifest.

## Current input status

`MATERIALIZATION_REQUIRED`. The deterministic compact input is a public ABI proxy only; it is not a formal scoring input or GPU baseline input. Its mask profile preserves the discrete projection/mask contract without claiming checkpoint geometry.

## Scoring

The standard quality gate applies only after formal materialized inputs are bound.
