# qk_scores__gpt_neo_p90_prefill

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Matrix Multiplication`
- Problem: `batched_gemm`
- Semantic role: `qk_scores`
- Public operation: `S = Q @ K^T`
- Tensor boundary: per-head post-RoPE query rows x transposed per-head key rows; the 1/sqrt(d) scale, causal mask, and softmax are outside this public product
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

- Source profile: `MM-B01` (GPT-Neo MHA QK scores prefill)
- Source shape: `gpt_neo_p90_prefill`
