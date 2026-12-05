# visual_depthwise_preprocessor__internimage_stage2_landscape_512x704

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Convolution`
- Problem: `depthwise_convolution`
- Semantic role: `visual_depthwise_preprocessor`
- Public operation: `Y[c] = sum_j W[c,0,j] * Xpad[c, ...+j]  (one independent kernel per channel; groups == channels)`
- Tensor boundary: normalized correlated visual feature x[B,C,H,W] into the ordinary depthwise 3x3 spatial conv of the DCNv3 preprocessor; conv weight W[C,1,3,3] with same padding 1 and bias; dynamic deformable sampling that consumes the preprocessor output is excluded (NO_L1)
- Shape: `{"aligned_input": [512, 704], "batch": 1, "channels": 256, "height": 32, "shape_id": "internimage_stage2_landscape_512x704", "width": 44, "workload_rows": 851}`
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

- Source profile: `CV-D03` (InternImage DCNv3 ordinary visual depthwise preprocessor)
- Source shape: `internimage_stage2_landscape_512x704`
