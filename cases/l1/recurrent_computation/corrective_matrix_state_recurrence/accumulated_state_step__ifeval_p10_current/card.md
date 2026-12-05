# accumulated_state_step__ifeval_p10_current

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Recurrent Computation`
- Problem: `corrective_matrix_state_recurrence`
- Semantic role: `accumulated_state_step`
- Public operation: `Stilde_t = alpha_t*S_{t-1}; p_t = Stilde_t^T @ k_t; e_t = v_t - p_t; S_t = Stilde_t + beta_t*outer(k_t, e_t); y_t = S_t^T @ (q_t / sqrt(d_k))`
- Tensor boundary: Warm up the same recurrence for P raw-prompt steps, then expose incoming state and directly generated current operands; no generated token or P+1 warm-up is used.
- Shape: `{"key_head_dim": 128, "num_k_heads": 16, "num_v_heads": 16, "scored_steps": 1, "seq_len": 26, "shape_id": "ifeval_p10_current", "value_head_dim": 128, "warmup_len": 25}`
- Dtype: `{'execution_target': 'bfloat16', 'boundary_operand_generation': 'float32', 'note': 'Operands and warm-up state are generated in float32. No scored operation, output, or final state is materialized.'}`
- Fixed/build-time operands: `none`
- Runtime operands: `incoming_state, current_operands`

## Contract and evidence

`meta.json` is normative for the complete operand distributions, normalization,
sharing/occupancy/index/trajectory relations, resolved generator parameters,
and shape and numerical-property evidence. The Case generator is
`kacobench.inputs.l1.case_generator.materialize_case_input(case_meta, seed)`; one
caller-supplied seed produces one complete public payload.

The Case does not define how many seeds a shared evaluator uses or how results
from multiple executions are aggregated.

## Provenance

- Source profile: `RC-C02` (Gated DeltaNet corrective recurrence, single step from accumulated state)
- Source shape: `ifeval_p10_current`
