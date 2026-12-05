# pv_context__qwen_cnndm_p90_decode

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Matrix Multiplication`
- Problem: `batched_gemm`
- Semantic role: `pv_context`
- Public operation: `O = P @ V`
- Tensor boundary: current attention probability row x per-head value rows after appending the current value; the score/mask/softmax path that produces P is upstream of this public product
- Shape: `{"d": 128, "hkv": 16, "hq": 16, "l": 1455, "m": 1, "past_len": 1454, "shape_id": "qwen_cnndm_p90_decode"}`
- Dtype: `bfloat16`
- Fixed/build-time operands: `product, hq, hkv`
- Runtime operands: `left, right_physical`

## Contract and evidence

`meta.json` is normative for the complete operand distributions, normalization,
sharing/occupancy/index/trajectory relations, resolved generator parameters,
and shape and numerical-property evidence. The Case generator is
`kacobench.inputs.l1.case_generator.materialize_case_input(case_meta, seed)`; one
caller-supplied seed produces one complete public payload.

The Case does not define how many seeds a shared evaluator uses or how results
from multiple executions are aggregated.

## Provenance

- Source profile: `MM-B09` (Qwen MHA PV context decode)
- Source shape: `qwen_cnndm_p90_decode`
