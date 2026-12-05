# accumulated_state_step__sequence_len24

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Recurrent Computation`
- Problem: `elementwise_vector_state_recurrence`
- Semantic role: `accumulated_state_step`
- Public operation: `h_t[d,n] = a_t[d,n]*h_{t-1}[d,n] + u_t[d]*B_t[n]; y_t[d] = sum_n C_t[n]*h_t[d,n] + D[d]*x_t[d]`
- Tensor boundary: Use a directly observed length-24 HellaSwag scoring trajectory. Warm up its first 23 causal steps with the same recurrence, then expose the 24th step's operands together with the resulting nonzero incoming state. Materialization does not execute the public current step and stores neither its output nor post-step state.
- Shape: `{"d_inner": 5120, "d_state": 16, "scored_steps": 1, "seq_len": 24, "shape_id": "sequence_len24", "warmup_len": 23}`
- Dtype: `{'execution_target': 'float16', 'materialization_and_warmup': 'float32', 'note': 'Operands and any unscored warm-up state are materialized in float32 for exact causal continuity, then public execution operands/state use float16 to match the formal L3 recipe. RC-E01 starts from zero; RC-E02 exposes one step after a 23-step causal warm-up. No scored output or post-step state is materialized.'}`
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

- Source profile: `RC-E02` (Mamba-1 selective recurrence, single step from accumulated state)
- Source shape: `sequence_len24`
