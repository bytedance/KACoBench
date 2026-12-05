# projected_rope_gqa_prefill / separate_qkv_gqa

**Level** L2 · **Family** pairwise_interaction · **Operation** `projected_rope_separate_qkv_prefill`

RMSNorm, separate Q/K/V and output projections, RoPE causal GQA (fewer K/V heads than query heads), and prefill attention before the residual add. Projection biases are optional checkpoint tensors: a source package must include and execute every bias present in its checkpoint and omit absent biases. Projection layout and head geometry are part of the ABI, not metadata-only labels.

Formal sources: T4-2, VD1, A2. The compact deterministic input is public ABI support only.
