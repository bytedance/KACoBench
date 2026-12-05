# ffn_output_projection__internimage_stage0_modal_area

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Matrix Multiplication`
- Problem: `dense_gemm`
- Semantic role: `ffn_output_projection`
- Public operation: `C = A @ B`
- Tensor boundary: exact GELU output x FFN fc2 weight; bias excluded
- Shape: `{"k": 256, "m": 22528, "n": 64, "shape_id": "internimage_stage0_modal_area"}`
- Dtype: `float32`
- Fixed/build-time operands: `b`
- Runtime operands: `a`

## Contract and evidence

`meta.json` is normative for the complete operand distributions, normalization,
sharing/occupancy/index/trajectory relations, resolved generator parameters,
and shape and numerical-property evidence. The Case generator is
`kacobench.inputs.l1.case_generator.materialize_case_input(case_meta, seed)`; one
caller-supplied seed produces one complete public payload.

The Case does not define how many seeds a shared evaluator uses or how results
from multiple executions are aggregated.

## Provenance

- Source profile: `MM-D05` (InternImage post-GELU FFN output projection)
- Source shape: `internimage_stage0_modal_area`
