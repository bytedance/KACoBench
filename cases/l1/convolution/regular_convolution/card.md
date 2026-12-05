# Convolution / regular_convolution

This problem contains the formal KACo L1 Cases listed below.
Each Case binds one source-backed concrete shape to one complete joint
numerical and structural generation contract. Source profiles are
provenance only and are not a public hierarchy or scoring level.

- `detection_head_local__head_stride16_grid` — YOLOX-X multiscale local detection convolution — head_stride16_grid
- `detection_head_local__head_stride32_grid` — YOLOX-X multiscale local detection convolution — head_stride32_grid
- `detection_head_local__head_stride8_grid` — YOLOX-X multiscale local detection convolution — head_stride8_grid
- `first_spatial_compression__sam_neck_grid` — DeepSeek-OCR first 3x3 stride-2 spatial compression — sam_neck_grid
- `fpn_bottleneck__upernet_landscape_512x704` — InternImage-T UPerNet FPN bottleneck convolution — upernet_landscape_512x704
- `fpn_bottleneck__upernet_portrait_704x512` — InternImage-T UPerNet FPN bottleneck convolution — upernet_portrait_704x512
- `post_relu_stem__post_first_stem_relu` — Octo post-ReLU stem expansion convolution — post_first_stem_relu
- `raw_image_stem__primary_rgb_grid` — Octo raw-image stem expansion convolution — primary_rgb_grid
- `residual_block__unet_top_block_grid` — Stable Diffusion residual-block convolution — unet_top_block_grid
- `second_spatial_compression__post_net2_grid` — DeepSeek-OCR second 3x3 stride-2 spatial compression — post_net2_grid
- `skip_concat_contraction__unet_up_block_grid` — Stable Diffusion skip-concat contraction convolution — unet_up_block_grid
- `speech_downsampling__encoder_frames_p10` — Seamless speech sequence downsampling convolution — encoder_frames_p10
- `speech_downsampling__encoder_frames_p90` — Seamless speech sequence downsampling convolution — encoder_frames_p90

The shared evaluator protocol decides how many seeds to run and how to
aggregate them; this problem directory declares no sampling count.
