# Prepared GQA prefill — standard scale

Prepared post-position Q/K/V enter numerically stable causal grouped-query attention directly. The scale is the checkpoint-standard `1/sqrt(head_dim)`. Projection, normalization, positional encoding, output projection and residual addition are outside this mechanism-core boundary. The reference follows the final L3 SDPA boundary without asserting a fused kernel's internal accumulation dtype.
