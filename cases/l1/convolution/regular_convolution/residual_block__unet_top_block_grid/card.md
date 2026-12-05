# residual_block__unet_top_block_grid

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Convolution`
- Problem: `regular_convolution`
- Semantic role: `residual_block`
- Public operation: `Y[co] = sum_{ci,j} W[co,ci,j] * Xpad[ci, stride*.+j] (regular cross-channel convolution; groups=1)`
- Tensor boundary: Stable Diffusion v1.4 ResnetBlock2D GroupNorm(32)+SiLU output X[1,320,64,64] and fixed W[320,320,3,3] into conv1 stride 1 pad 1
- Shape: `{"batch": 1, "channels": 320, "height": 64, "shape_id": "unet_top_block_grid", "width": 64}`
- Dtype: `float16`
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

- Source profile: `CV-R07` (Stable Diffusion residual-block convolution)
- Source shape: `unet_top_block_grid`
