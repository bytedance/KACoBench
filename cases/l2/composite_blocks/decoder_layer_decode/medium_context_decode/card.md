# decoder_layer_decode / medium_context_decode

**Level** L2 · **Family** composite_blocks · **Operation** `qwen18_decoder_layer_decode_cache_update`

Complete Qwen-1.8B decoder layer: pre-attention RMSNorm, one packed biased QKV projection, FP32 full-width split-half RoPE with Q/K restored to BF16, causal MHA, bias-free attention output and residual, then RMSNorm, bias-free `w1(x) * SiLU(w2(x))`, bias-free FFN output, and the second residual. Decode appends current K/V to a coherent legal prefix cache and returns the updated state.

`medium` is the middle empirical-rank third of all 512 exact-tokenizer CNN/DailyMail prompts under `docs/l2_materialization_cli.md#qwen-18b-workload-selection`. Formal decode starts after the complete prompt prefill and uses the first greedy-generated token; the compact `64`-token public tensor only exercises the ABI.
