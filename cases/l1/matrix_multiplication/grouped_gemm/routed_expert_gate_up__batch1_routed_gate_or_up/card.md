# routed_expert_gate_up__batch1_routed_gate_or_up

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Matrix Multiplication`
- Problem: `grouped_gemm`
- Semantic role: `routed_expert_gate_up`
- Public operation: `C_e = A_e @ B_e for each active routed expert group e`
- Tensor boundary: normalized routed hidden x one routed-expert gate-or-up weight, materialized once per active expert group
- Shape: `{"active_experts": 6, "k": 1280, "m": 1, "n": 896, "shape_id": "batch1_routed_gate_or_up"}`
- Dtype: `bfloat16`
- Fixed/build-time operands: `experts[].group_index, experts[].operator_role, experts[].b`
- Runtime operands: `experts[].group_index, experts[].operator_role, experts[].a`

## Contract and evidence

`meta.json` is normative for the complete operand distributions, normalization,
sharing/occupancy/index/trajectory relations, resolved generator parameters,
and shape and numerical-property evidence. The Case generator is
`kacobench.inputs.l1.case_generator.materialize_case_input(case_meta, seed)`; one
caller-supplied seed produces one complete public payload.

The Case does not define how many seeds a shared evaluator uses or how results
from multiple executions are aggregated.

## Provenance

- Source profile: `MM-G01` (DeepSeek-OCR routed-expert gate/up)
- Source shape: `batch1_routed_gate_or_up`
