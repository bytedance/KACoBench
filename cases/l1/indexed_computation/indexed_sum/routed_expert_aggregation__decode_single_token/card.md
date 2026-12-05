# routed_expert_aggregation__decode_single_token

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Indexed Computation`
- Problem: `indexed_sum`
- Semantic role: `routed_expert_aggregation`
- Public operation: `out[d] = sum over allowed sources s of weight[d,s] * value[s]`
- Tensor boundary: per-token routed weights, route-aligned signed expert-output vectors, and the token destination relation
- Shape: `{"hidden": 1280, "n_routed_experts": 64, "num_experts_per_tok": 6, "num_tokens": 1, "shape_id": "decode_single_token"}`
- Dtype: `['float32', 'int64']`
- Fixed/build-time operands: `none`
- Runtime operands: `weights, values, source_indices_or_expert_ids, destination_relation`

## Contract and evidence

`meta.json` is normative for the complete operand distributions, normalization,
sharing/occupancy/index/trajectory relations, resolved generator parameters,
and shape and numerical-property evidence. The Case generator is
`kacobench.inputs.l1.case_generator.materialize_case_input(case_meta, seed)`; one
caller-supplied seed produces one complete public payload.

The Case does not define how many seeds a shared evaluator uses or how results
from multiple executions are aggregated.

## Provenance

- Source profile: `IX-S02` (DeepSeek-OCR routed expert output aggregation)
- Source shape: `decode_single_token`
