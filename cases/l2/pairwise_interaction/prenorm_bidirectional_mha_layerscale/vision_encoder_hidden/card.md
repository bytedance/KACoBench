# prenorm_bidirectional_mha_layerscale / vision_encoder_hidden

**Level** L2 · **Family** pairwise_interaction · **Operation** `prenorm_bidirectional_mha_layerscale`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`frozen_pairwise_reference` (generator `frozen_pairwise`).

## Operation
LayerNorm hidden states, project Q/K/V, perform full bidirectional attention, output-project, and apply a learned per-channel LayerScale before residual add.

## Shapes / parameters
`hidden_size=64`, `heads=4`, `head_dim=16`, `seq_len=17`, `batch_size=2`

- **Reference dtype:** `bf16`
- **Input class:** random — generated deterministically from `seed`.
- **Parameter provenance:** DINOv2 projected pre-norm attention with learned per-channel LayerScale.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.

## V4 DINOv2 formal source

raw encoder hidden through biased norm1, biased fused Q/K/V projection, global bidirectional attention, biased output projection and layer_scale1; output is the scaled attention branch update before residual addition. Formal scoring uses FP32 tensors governed by the complete frozen L3 phase precision context from one source package whose shallow/middle/deep scoring inputs use eligible layers 0/20/39 and the same frozen CIFAR-100 workload sample. Patch embedding and position interpolation remain handoff support. The public proxy is ABI-only.
