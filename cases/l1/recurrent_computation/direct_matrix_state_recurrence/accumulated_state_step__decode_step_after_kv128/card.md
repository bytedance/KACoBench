# accumulated_state_step__decode_step_after_kv128

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Recurrent Computation`
- Problem: `direct_matrix_state_recurrence`
- Semantic role: `accumulated_state_step`
- Public operation: `S_t^(h) = a_t^(h)*S_{t-1}^(h) + dt_t^(h)*outer(x_t^(h), B_t^(g(h))); y_t^(h) = S_t^(h) @ C_t^(g(h)) + D^(h)*x_t^(h)`
- Tensor boundary: Warm up the same recurrence for frozen kv_len=128, then expose incoming state and one current-step operand set.
- Shape: `{"head_dim": 32, "num_groups": 1, "num_heads": 48, "scored_steps": 1, "seq_len": 129, "shape_id": "decode_step_after_kv128", "state_size": 128, "warmup_len": 128}`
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

- Source profile: `RC-D02` (Mamba-2/SSD matrix-state recurrence, single step from accumulated matrix state)
- Source shape: `decode_step_after_kv128`
