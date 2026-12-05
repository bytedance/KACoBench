# gelu_feed_forward_with_layernorm / compact_sequence

**Level** L2 · **Family** positionwise_channel_transform · **Operation** `gelu_feed_forward_with_layernorm`

final_layer_norm output through biased fc1, exact GELU, ffn_layernorm over the 8192-wide intermediate state and biased fc2; excludes outer final_layer_norm, dropout and residual addition. Formal scoring uses FP32 tensors governed by the complete frozen L3 phase precision context captured from real M1-2 COCO generation prefixes. The public proxy is ABI-only.
