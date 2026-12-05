# multiscale_skip_feature_fusion / two_scale_features

**Level** L2 · **Family** composite_blocks · **Operation** `multiscale_skip_feature_fusion`

Formal FP16 inputs are captured from the official Stable Diffusion v1.4 50-step COCO forward at the shallow/middle/deep eligible ResnetBlock2D modules. The public proxy remains ABI-only.

## Operation
Concatenate an already-upsampled decoder feature with its same-resolution
encoder skip, then execute the immediately following source-faithful Stable
Diffusion residual block. Decoder and skip channel widths may differ; the
post-concatenation shortcut is identity or the checkpoint 1x1 projection.

## Shapes / parameters
The deterministic public proxy uses `batch_size=2`, decoder/skip/out channels
`32/32/32`, `condition_size=128`, `groups=32`, `height=12`, `width=12`. Formal
geometry is owned by each materialized V5 package.

- **Reference dtype:** `fp16`, inherited from the frozen V5 pipeline phase.
- **Input class:** random — generated deterministically from `seed`.
- **Parameter provenance:** Stable Diffusion v1.4 U-Net skip path; formal
  encoder and decoder features must come from the same denoising forward and
  stage. Public proxy tensors are ABI-only and cannot replace those inputs.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
