# kv_projection__gsm8k_p10_prefill

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Matrix Multiplication`
- Problem: `dense_gemm`
- Semantic role: `kv_projection`
- Public operation: `C = A @ B`
- Tensor boundary: post-input-RMSNorm decoder hidden x one K-or-V projection weight
- Shape: `{"k": 4096, "m": 1010, "n": 1024, "shape_id": "gsm8k_p10_prefill"}`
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

- Source profile: `MM-D03` (Mistral K/V projection prefill)
- Source shape: `gsm8k_p10_prefill`
