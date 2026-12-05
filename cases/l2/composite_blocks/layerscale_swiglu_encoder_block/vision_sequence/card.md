# layerscale_swiglu_encoder_block / vision_sequence

**Level** L2 · **Family** composite_blocks · **Operation** `layerscale_swiglu_encoder_block`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_structural_reference` (generator `frozen_structural`).

## Operation
Pre-LayerNorm bidirectional attention and SwiGLU feed-forward branches, each followed by learned LayerScale and a residual addition.

## Shapes / parameters
`hidden_size=64`, `intermediate_size=128`, `heads=4`, `seq_len=17`, `batch_size=2`

- **Reference dtype:** `bf16`
- **Input class:** random — generated deterministically from `seed`.
- **Parameter provenance:** DINOv2 pre-norm SwiGLU encoder layer with per-branch LayerScale.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.

## V4 DINOv2 formal source

complete Dinov2Layer: biased norm1, global attention, output projection, layer_scale1 and residual, followed by biased norm2, fused biased SwiGLU, layer_scale2 and residual. Formal scoring uses FP32 tensors governed by the complete frozen L3 phase precision context from one source package whose shallow/middle/deep scoring inputs use eligible layers 0/20/39 and the same frozen CIFAR-100 workload sample. Patch embedding and position interpolation remain handoff support. The public proxy is ABI-only.
