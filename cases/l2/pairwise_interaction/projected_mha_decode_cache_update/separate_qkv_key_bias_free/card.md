# projected_mha_decode_cache_update / separate_qkv_key_bias_free

**Level** L2 · **Family** pairwise_interaction · **Operation** `projected_mha_decode_cache_update_key_bias_free`

## Frozen computation contract

Biased LayerNorm, separate Q/V-biased and K-bias-free projections, biased output projection, and a legal current-token append to the coherent self-attention K/V cache. The absent K bias is reflected in the operator ABI; it is not represented by a zero tensor.

## Current input status

`BLOCKED_BY_L3_A1_WORKLOAD`. Whisper A1 must first adopt a legal generation configuration. This compact deterministic input is public ABI support only and cannot enter formal baseline or scoring.
