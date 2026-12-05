# raw_image_stem__primary_rgb_grid

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Convolution`
- Problem: `regular_convolution`
- Semantic role: `raw_image_stem`
- Public operation: `Y[co] = sum_{ci,j} W[co,ci,j] * Xpad[ci, stride*.+j] (regular cross-channel convolution; groups=1)`
- Tensor boundary: Octo-normalized raw image X[1,3,256,256] in [-1,1] and the effective per-filter-standardized W[32,3,3,3] into the first SmallStem16 Conv2d stride 2 pad 1
- Shape: `{"batch": 1, "channels": 3, "height": 256, "shape_id": "primary_rgb_grid", "width": 256}`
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

- Source profile: `CV-R04` (Octo raw-image stem expansion convolution)
- Source shape: `primary_rgb_grid`
