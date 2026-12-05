# projected_rope_gqa_decode_cache_update / packed_qkv_mha

**Level** L2 · **Family** pairwise_interaction · **Operation** `projected_rope_packed_qkv_decode_cache_update`

RMSNorm, one packed biased QKV projection, FP32 full-width split-half RoPE with Q/K restored to BF16, causal MHA (K/V heads equal query heads), a bias-free output projection, and a coherent K/V cache append before the residual add. Projection layout, rotary layout and head geometry are part of the ABI, not metadata-only labels.

Formal source: T3-2 Qwen-1.8B under the frozen CNN/DailyMail generation workload. The compact deterministic input is public ABI support only; formal scoring uses the panel-v1 source package with a real same-prefix cache.
