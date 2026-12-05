# gated_temporal_conv__conformer_frames_p90

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Convolution`
- Problem: `depthwise_convolution`
- Semantic role: `gated_temporal_conv`
- Public operation: `Y[c] = sum_j W[c,0,j] * Xpad[c, ...+j]  (one independent kernel per channel; groups == channels)`
- Tensor boundary: post-GLU Conformer branch x[B,C,T] into the wide depthwise causal conv1d; conv1d fixed weight W[C,1,K] and left-only causal padding K-1; the following depthwise-LayerNorm and activation are outside the public operation
- Shape: `{"batch": 1, "channels": 1024, "length": 1100, "percentile": "p90", "sample_length": 352320, "shape_id": "conformer_frames_p90"}`
- Dtype: `float32`
- Fixed/build-time operands: `weight, bias, spatial_rank, conv_spec`
- Runtime operands: `x`

## Contract and evidence

`meta.json` is normative for the complete operand distributions, normalization,
sharing/occupancy/index/trajectory relations, resolved generator parameters,
and shape and numerical-property evidence. The Case generator is
`kacobench.inputs.l1.case_generator.materialize_case_input(case_meta, seed)`; one
caller-supplied seed produces one complete public payload.

The Case does not define how many seeds a shared evaluator uses or how results
from multiple executions are aggregated.

## Provenance

- Source profile: `CV-D02` (Seamless Conformer gated temporal wide depthwise convolution)
- Source shape: `conformer_frames_p90`
