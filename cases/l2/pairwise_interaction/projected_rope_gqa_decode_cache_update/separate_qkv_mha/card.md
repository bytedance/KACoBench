# projected_rope_gqa_decode_cache_update / separate_qkv_mha

**Level** L2 · **Family** pairwise_interaction · **Operation** `projected_rope_separate_qkv_decode_cache_update`

RMSNorm, bias-free separate Q/K/V and output projections, RoPE causal MHA (K/V heads equal query heads), and a coherent K/V cache append before the residual add. Projection layout and head geometry are part of the ABI, not metadata-only labels.

Formal sources: V1. Status: `BLOCKED_BY_MISSING_SOURCE_ASSETS`. The compact deterministic input is public ABI support only.
