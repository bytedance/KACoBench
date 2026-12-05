# post_relu_stem__post_first_stem_relu

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Convolution`
- Problem: `regular_convolution`
- Semantic role: `post_relu_stem`
- Public operation: `Y[co] = sum_{ci,j} W[co,ci,j] * Xpad[ci, stride*.+j] (regular cross-channel convolution; groups=1)`
- Tensor boundary: the same instance's first SmallStem ConvWS->GroupNorm->ReLU output X[1,32,128,128] and effective standardized W[96,32,3,3] into the second Conv2d stride 2 pad 1
- Shape: `{"batch": 1, "channels": 32, "height": 128, "shape_id": "post_first_stem_relu", "width": 128}`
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

- Source profile: `CV-R05` (Octo post-ReLU stem expansion convolution)
- Source shape: `post_first_stem_relu`
