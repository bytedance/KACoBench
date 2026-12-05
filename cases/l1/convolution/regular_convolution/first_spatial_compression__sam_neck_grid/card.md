# first_spatial_compression__sam_neck_grid

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Convolution`
- Problem: `regular_convolution`
- Semantic role: `first_spatial_compression`
- Public operation: `Y[co] = sum_{ci,j} W[co,ci,j] * Xpad[ci, stride*.+j] (regular cross-channel convolution; groups=1)`
- Tensor boundary: post-LayerNorm2d SAM neck feature X[1,256,32,32] and fixed W[512,256,3,3] into net_2 Conv2d stride 2 pad 1 without bias
- Shape: `{"batch": 1, "channels": 256, "height": 32, "shape_id": "sam_neck_grid", "width": 32}`
- Dtype: `bfloat16`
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

- Source profile: `CV-R02` (DeepSeek-OCR first 3x3 stride-2 spatial compression)
- Source shape: `sam_neck_grid`
