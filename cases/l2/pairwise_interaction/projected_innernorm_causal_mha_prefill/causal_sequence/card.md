# projected_innernorm_causal_mha_prefill / causal_sequence

**Level** L2 · **Family** pairwise_interaction · **Operation** `projected_innernorm_causal_mha_prefill`

self_attn_layer_norm output sequence through separate biased Q/K/V projections, full causal self-attention with no prior cache, merged-context inner_attn_ln and biased out_proj; output is the branch update before dropout, residual addition and the following FFN. Formal scoring uses FP32 tensors governed by the complete frozen L3 phase precision context captured from real M1-2 COCO generation prefixes. The public proxy is ABI-only.
