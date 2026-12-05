# pv_context__gpt_neo_p90_prefill

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Matrix Multiplication`
- Problem: `batched_gemm`
- Semantic role: `pv_context`
- Public operation: `O = P @ V`
- Tensor boundary: per-head attention probability rows x per-head value rows; the score/mask/softmax path that produces P is upstream of this public product
- Shape: `{"d": 128, "hkv": 20, "hq": 20, "l": 60, "m": 60, "shape_id": "gpt_neo_p90_prefill"}`
- Dtype: `float32`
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

- Source profile: `MM-B07` (GPT-Neo MHA PV context prefill)
- Source shape: `gpt_neo_p90_prefill`
