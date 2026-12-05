# shared_expert_down__batch1_shared_down

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Matrix Multiplication`
- Problem: `dense_gemm`
- Semantic role: `shared_expert_down`
- Public operation: `C = A @ B`
- Tensor boundary: post-SwiGLU shared-expert activation x packed shared-expert down weight
- Shape: `{"k": 1792, "m": 1, "n": 1280, "shape_id": "batch1_shared_down"}`
- Dtype: `bfloat16`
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

- Source profile: `MM-D07` (DeepSeek-OCR shared-expert down)
- Source shape: `batch1_shared_down`
