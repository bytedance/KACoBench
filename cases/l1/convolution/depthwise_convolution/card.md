# Convolution / depthwise_convolution

This problem contains the formal KACo L1 Cases listed below.
Each Case binds one source-backed concrete shape to one complete joint
numerical and structural generation contract. Source profiles are
provenance only and are not a public hierarchy or scoring level.

- `causal_channel_conv__sequence_len24` — Mamba short causal per-channel 1D convolution — sequence_len24
- `gated_temporal_conv__conformer_frames_p10` — Seamless Conformer gated temporal wide depthwise convolution — conformer_frames_p10
- `gated_temporal_conv__conformer_frames_p90` — Seamless Conformer gated temporal wide depthwise convolution — conformer_frames_p90
- `visual_depthwise_preprocessor__internimage_stage1_landscape_512x704` — InternImage DCNv3 ordinary visual depthwise preprocessor — internimage_stage1_landscape_512x704
- `visual_depthwise_preprocessor__internimage_stage1_portrait_704x512` — InternImage DCNv3 ordinary visual depthwise preprocessor — internimage_stage1_portrait_704x512
- `visual_depthwise_preprocessor__internimage_stage2_landscape_512x704` — InternImage DCNv3 ordinary visual depthwise preprocessor — internimage_stage2_landscape_512x704
- `visual_depthwise_preprocessor__internimage_stage2_portrait_704x512` — InternImage DCNv3 ordinary visual depthwise preprocessor — internimage_stage2_portrait_704x512

The shared evaluator protocol decides how many seeds to run and how to
aggregate them; this problem directory declares no sampling count.
