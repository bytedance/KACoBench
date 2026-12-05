# projected_innernorm_causal_mha_decode / cache_update

**Level** L2 · **Family** pairwise_interaction · **Operation** `projected_innernorm_causal_mha_decode`

single current self_attn_layer_norm output plus same-trajectory prior K/V through biased Q/K/V projection, current K/V append, causal attention, merged-context inner_attn_ln and biased out_proj; returns branch update and the coherently extended K/V cache. Formal scoring uses FP32 tensors governed by the complete frozen L3 phase precision context captured from real M1-2 COCO generation prefixes. The public proxy is ABI-only.
