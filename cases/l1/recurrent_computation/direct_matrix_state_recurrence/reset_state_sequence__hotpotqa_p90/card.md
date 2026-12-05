# reset_state_sequence__hotpotqa_p90

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Recurrent Computation`
- Problem: `direct_matrix_state_recurrence`
- Semantic role: `reset_state_sequence`
- Public operation: `S_t^(h) = a_t^(h)*S_{t-1}^(h) + dt_t^(h)*outer(x_t^(h), B_t^(g(h))); y_t^(h) = S_t^(h) @ C_t^(g(h)) + D^(h)*x_t^(h)`
- Tensor boundary: Full recurrence operands from S_0=0 at p10/p90 complete formatted HotpotQA prompt lengths.
- Shape: `{"head_dim": 32, "num_groups": 1, "num_heads": 48, "scored_steps": 1777, "seq_len": 1777, "shape_id": "hotpotqa_p90", "state_size": 128, "warmup_len": 0}`
- Dtype: `{'execution_target': 'bfloat16', 'materialization_and_warmup': 'float32', 'note': 'RC-D01 exposes a full scored operand trajectory from exact zero state; RC-D02 exposes one step after warm-up. No scored work, output, or final state is materialized.'}`
- Fixed/build-time operands: `D`
- Runtime operands: `incoming_state, current_operands_except_D`

## Contract and evidence

`meta.json` is normative for the complete operand distributions, normalization,
sharing/occupancy/index/trajectory relations, resolved generator parameters,
and shape and numerical-property evidence. The Case generator is
`kacobench.inputs.l1.case_generator.materialize_case_input(case_meta, seed)`; one
caller-supplied seed produces one complete public payload.

The Case does not define how many seeds a shared evaluator uses or how results
from multiple executions are aggregated.

## Provenance

- Source profile: `RC-D01` (Mamba-2/SSD matrix-state recurrence, sequence from reset state)
- Source shape: `hotpotqa_p90`
