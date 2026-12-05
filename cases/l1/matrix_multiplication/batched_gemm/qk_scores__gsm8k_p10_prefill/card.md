# qk_scores__gsm8k_p10_prefill

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Matrix Multiplication`
- Problem: `batched_gemm`
- Semantic role: `qk_scores`
- Public operation: `S = Q @ K^T`
- Tensor boundary: per-head post-RoPE query rows x transposed per-head key rows; the 1/sqrt(d) scale, causal mask, and softmax are outside this public product
- Shape: `{"d": 128, "hkv": 8, "hq": 32, "l": 1010, "m": 1010, "shape_id": "gsm8k_p10_prefill"}`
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

- Source profile: `MM-B02` (Mistral GQA QK scores prefill)
- Source shape: `gsm8k_p10_prefill`
