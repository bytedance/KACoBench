# blockwise_value_aggregation__history2_steady_step

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Indexed Computation`
- Problem: `indexed_sum`
- Semantic role: `blockwise_value_aggregation`
- Public operation: `out[d] = sum over allowed sources s of weight[d,s] * value[s]`
- Tensor boundary: per-destination softmax weights over Octo-allowed sources, per-head value rows, and the destination relation
- Shape: `{"groups": [{"key_valid": true, "kind": "task", "name": "task", "size": 16, "timestep": null}, {"key_valid": true, "kind": "obs", "name": "primary_t0", "size": 256, "timestep": 0}, {"key_valid": false, "kind": "obs", "name": "wrist_t0", "size": 64, "timestep": 0}, {"key_valid": true, "kind": "readout", "name": "readout_t0", "size": 1, "timestep": 0}, {"key_valid": true, "kind": "obs", "name": "primary_t1", "size": 256, "timestep": 1}, {"key_valid": false, "kind": "obs", "name": "wrist_t1", "size": 64, "timestep": 1}, {"key_valid": true, "kind": "readout", "name": "readout_t1", "size": 1, "timestep": 1}], "head_dim": 64, "num_heads": 12, "shape_id": "history2_steady_step", "timesteps": 2}`
- Dtype: `float32`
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

- Source profile: `IX-S01` (Octo blockwise normalized value aggregation)
- Source shape: `history2_steady_step`
