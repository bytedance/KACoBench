# decoder_layer_prefill / medium_prefill_geometry

**Level** L2 · **Family** composite_blocks · **Operation** `qwen18_decoder_layer_prefill`

Complete Qwen-1.8B decoder layer: pre-attention RMSNorm, one packed biased QKV projection, FP32 full-width split-half RoPE with Q/K restored to BF16, causal MHA, bias-free attention output and residual, then RMSNorm, bias-free `w1(x) * SiLU(w2(x))`, bias-free FFN output, and the second residual.

`medium` is the middle empirical-rank third of all 512 exact-tokenizer CNN/DailyMail prompts under `docs/l2_materialization_cli.md#qwen-18b-workload-selection`. The compact `64`-token public tensor only exercises the ABI. Formal lengths, complete weights, real activations/cache and precision context come from T3-2 materialized manifests.
