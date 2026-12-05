# shared_expert_gate_up__batch1_shared_gate_or_up

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Matrix Multiplication`
- Problem: `dense_gemm`
- Semantic role: `shared_expert_gate_up`
- Public operation: `C = A @ B`
- Tensor boundary: normalized pre-MoE hidden x one packed shared-expert gate-or-up weight
- Shape: `{"k": 1280, "m": 1, "n": 1792, "shape_id": "batch1_shared_gate_or_up"}`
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

- Source profile: `MM-D06` (DeepSeek-OCR shared-expert gate/up)
- Source shape: `batch1_shared_gate_or_up`
