# second_spatial_compression__post_net2_grid

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Convolution`
- Problem: `regular_convolution`
- Semantic role: `second_spatial_compression`
- Public operation: `Y[co] = sum_{ci,j} W[co,ci,j] * Xpad[ci, stride*.+j] (regular cross-channel convolution; groups=1)`
- Tensor boundary: the same instance's direct CV-R02 convolution output X[1,512,16,16] and fixed W[1024,512,3,3] into net_3 Conv2d stride 2 pad 1; no activation or normalization intervenes
- Shape: `{"batch": 1, "channels": 512, "height": 16, "shape_id": "post_net2_grid", "width": 16}`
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

- Source profile: `CV-R03` (DeepSeek-OCR second 3x3 stride-2 spatial compression)
- Source shape: `post_net2_grid`
