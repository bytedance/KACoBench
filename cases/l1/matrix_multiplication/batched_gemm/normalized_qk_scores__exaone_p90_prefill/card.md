# normalized_qk_scores__exaone_p90_prefill

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Matrix Multiplication`
- Problem: `batched_gemm`
- Semantic role: `normalized_qk_scores`
- Public operation: `S = Q @ K^T`
- Tensor boundary: per-head QK-normalized post-RoPE query rows x transposed per-head QK-normalized key rows; scale/mask/softmax are outside this public product
- Shape: `{"d": 64, "hkv": 8, "hq": 32, "l": 250, "m": 250, "shape_id": "exaone_p90_prefill"}`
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

- Source profile: `MM-B05` (EXAONE QK-norm GQA scores prefill)
- Source shape: `exaone_p90_prefill`
