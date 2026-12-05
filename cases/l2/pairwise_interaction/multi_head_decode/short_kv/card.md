# multi_head_decode / short_kv

**Level** L2 · **Family** pairwise_interaction · **Operation** `decode_attention`

Formal scoring loads prepared Q/K/V captured jointly at the exact attention call from real selected-L3 single-token cached decode forwards. Projection, positional preparation, head merge, output projection, checkpoint loading, and tokenization are outside this mechanism-core boundary.

The separate public proxy is ABI-only and never participates in formal scoring.
