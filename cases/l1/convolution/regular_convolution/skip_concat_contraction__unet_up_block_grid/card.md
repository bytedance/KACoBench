# skip_concat_contraction__unet_up_block_grid

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Convolution`
- Problem: `regular_convolution`
- Semantic role: `skip_concat_contraction`
- Public operation: `Y[co] = sum_{ci,j} W[co,ci,j] * Xpad[ci, stride*.+j] (regular cross-channel convolution; groups=1)`
- Tensor boundary: aligned deep and shallow X branches [1,1280,16,16] each are concatenated, GroupNorm(32)+SiLU transformed into public X[1,2560,16,16], then convolved with W[1280,2560,3,3]; weight columns retain the two 1280-channel branch groups
- Shape: `{"batch": 1, "channels": 2560, "height": 16, "shape_id": "unet_up_block_grid", "width": 16}`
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

- Source profile: `CV-R08` (Stable Diffusion skip-concat contraction convolution)
- Source shape: `unet_up_block_grid`
