# fpn_bottleneck__upernet_landscape_512x704

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Convolution`
- Problem: `regular_convolution`
- Semantic role: `fpn_bottleneck`
- Public operation: `Y[co] = sum_{ci,j} W[co,ci,j] * Xpad[ci, stride*.+j] (regular cross-channel convolution; groups=1)`
- Tensor boundary: for each source-backed orientation, four native InternImage-T stages are independently projected to 512 channels, resized to the orientation's finest stride-4 grid, and concatenated as public X[1,2048,H/4,W/4]; W[512,2048,3,3] retains four 512-column groups. The retained aligned input geometries 512x704 and 704x512 remain distinct convolution shapes.
- Shape: `{"aligned_input": [512, 704], "batch": 1, "channels": 2048, "height": 128, "native_grids": [[128, 176], [64, 88], [32, 44], [16, 22]], "shape_id": "upernet_landscape_512x704", "width": 176, "workload_rows": 851}`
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

- Source profile: `CV-R09` (InternImage-T UPerNet FPN bottleneck convolution)
- Source shape: `upernet_landscape_512x704`
