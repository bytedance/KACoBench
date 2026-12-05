# time_conditioned_residual_conv / latent_feature_map

**Level** L2 · **Family** composite_blocks · **Operation** `time_conditioned_residual_conv`

Formal FP16 inputs are captured from the official Stable Diffusion v1.4 50-step COCO forward at the shallow/middle/deep eligible ResnetBlock2D modules. The public proxy remains ABI-only.

## Operation
One Stable-Diffusion-style residual block: checkpoint GroupNorm affine
parameters, SiLU and biased 3x3 convolutions; SiLU plus a biased timestep
projection between the convolutions; identity or checkpoint 1x1 skip; residual
sum divided by the checkpoint output scale. Inference dropout is identity and
is not timed as an effective operation.

## Shapes / parameters
The deterministic public proxy uses `batch_size=2`, `channels=32`,
`condition_size=128`, `groups=32`, `height=16`, `width=16`. Formal geometry is
owned by each materialized V5 package.

- **Reference dtype:** `fp16`, inherited from the frozen V5 pipeline phase.
- **Input class:** random — generated deterministically from `seed`.
- **Parameter provenance:** Stable Diffusion v1.4 U-Net residual block;
  timestep condition is materialized at handoff. Formal packages retain norm,
  convolution, condition-projection and optional skip-projection biases.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
