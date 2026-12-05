# detection_head_local__head_stride16_grid

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Convolution`
- Problem: `regular_convolution`
- Semantic role: `detection_head_local`
- Public operation: `Y[co] = sum_{ci,j} W[co,ci,j] * Xpad[ci, stride*.+j] (regular cross-channel convolution; groups=1)`
- Tensor boundary: post-BatchNorm+SiLU YOLOX-X head feature X[1,320,H,W] and fixed W[320,320,3,3] into a regular BaseConv 3x3 stride 1 pad 1; H=W in {80,40,20}
- Shape: `{"batch": 1, "channels": 320, "height": 40, "shape_id": "head_stride16_grid", "width": 40}`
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

- Source profile: `CV-R06` (YOLOX-X multiscale local detection convolution)
- Source shape: `head_stride16_grid`
