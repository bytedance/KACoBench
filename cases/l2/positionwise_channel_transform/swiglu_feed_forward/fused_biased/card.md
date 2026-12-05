# swiglu_feed_forward / fused_biased

**Level** L2 · **Family** positionwise_channel_transform · **Operation** `swiglu_feed_forward_fused_biased`

The frozen boundary contains one fused biased gate/value projection and biased output projection. Sources: V4. The layouts are different operator ABIs, not shape variants.

`MATERIALIZATION_REQUIRED`: this compact deterministic input is public ABI support only. Formal packages preserve complete checkpoint tensors, real activations, geometry, and frozen-L3 phase precision context.

## V4 DINOv2 fused-biased SwiGLU FFN formal source

norm2 output hidden states [B, T, 1536] through the fused biased 1536-to-8192 projection, equal 4096/4096 gate/value split, SiLU(gate)*value gate-product and biased 4096-to-1536 output projection; output is the FFN branch update immediately before layer_scale2 and the second residual addition (norm2, layer_scale2 and the residual are excluded). Formal scoring uses FP32 tensors governed by the complete frozen L3 phase precision context from one source package whose shallow/middle/deep scoring inputs use eligible layers 0/20/39 and the same frozen CIFAR-100 workload sample. The public proxy is ABI-only. The separate_gate_up variant is not sourced from DINOv2.
