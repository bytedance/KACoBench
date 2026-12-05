# swiglu_feed_forward / separate_gate_up

**Level** L2 · **Family** positionwise_channel_transform · **Operation** `swiglu_feed_forward_separate_gate_up`

The frozen boundary contains separate bias-free gate/up projections and bias-free down projection. Sources: T3-2, VD1, A2. The layouts are different operator ABIs, not shape variants.

`MATERIALIZATION_REQUIRED`: this compact deterministic input is public ABI support only. Formal packages preserve complete checkpoint tensors, real activations, geometry, and frozen-L3 phase precision context.
