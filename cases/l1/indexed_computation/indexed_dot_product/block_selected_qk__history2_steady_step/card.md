# block_selected_qk__history2_steady_step

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Indexed Computation`
- Problem: `indexed_dot_product`
- Semantic role: `block_selected_qk`
- Public operation: `scores[b] = Q[q_group(b)] @ K[k_group(b)]^T for each allowed rectangular block b`
- Tensor boundary: per-head projected Q/K token rows plus the Octo allowed-block relation over token groups
- Shape: `{"groups": [{"key_valid": true, "kind": "task", "name": "task", "size": 16, "timestep": null}, {"key_valid": true, "kind": "obs", "name": "primary_t0", "size": 256, "timestep": 0}, {"key_valid": false, "kind": "obs", "name": "wrist_t0", "size": 64, "timestep": 0}, {"key_valid": true, "kind": "readout", "name": "readout_t0", "size": 1, "timestep": 0}, {"key_valid": true, "kind": "obs", "name": "primary_t1", "size": 256, "timestep": 1}, {"key_valid": false, "kind": "obs", "name": "wrist_t1", "size": 64, "timestep": 1}, {"key_valid": true, "kind": "readout", "name": "readout_t1", "size": 1, "timestep": 1}], "head_dim": 64, "num_heads": 12, "shape_id": "history2_steady_step", "timesteps": 2}`
- Dtype: `float32`
- Fixed/build-time operands: `none`
- Runtime operands: `q, k, groups, blocks`

## Contract and evidence

`meta.json` is normative for the complete operand distributions, normalization,
sharing/occupancy/index/trajectory relations, resolved generator parameters,
and shape and numerical-property evidence. The Case generator is
`kacobench.inputs.l1.case_generator.materialize_case_input(case_meta, seed)`; one
caller-supplied seed produces one complete public payload.

The Case does not define how many seeds a shared evaluator uses or how results
from multiple executions are aggregated.

## Provenance

- Source profile: `IX-D01` (Octo heterogeneous block-selected QK)
- Source shape: `history2_steady_step`
