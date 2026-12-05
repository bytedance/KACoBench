# projected_mha_prefill / packed_qkv_causal_sequence

**Level** L2 · **Family** pairwise_interaction · **Operation** `packed_qkv_projected_mha_prefill`

Checkpoint-native packed-QKV projected causal MHA prefill from the frozen B3
ProtGPT2 teacher-forced workload. The formal input is a real-forward
materialized package; the public proxy is ABI-only and cannot enter scoring.

Status: `MATERIALIZED`. The formal packages bind checkpoint revision
`ff981fc96771d6f6d3b6453f94772d3cb6c7b90b`, all 36 eligible attention
modules and one selected-source package. Its shallow/middle/deep FP32 scoring
inputs use layers 0/18/35 and the same frozen Swiss-Prot workload sample.
Runtime fails closed on missing or hash-mismatched assets. The compact public
proxy is only for ABI debugging.

## Operation boundary

The input includes hidden states before `ln_1`, its weights/bias/epsilon,
checkpoint-native packed `c_attn` weights/bias, `c_proj` weights/bias, head count
and attention scale. Preserve the native Conv1D weight orientation. Execute
LayerNorm, one packed QKV projection, split into Q/K/V, causal attention and
output projection. The separate `multi_head_prefill` case starts after projection
and consumes prepared Q/K/V instead.
