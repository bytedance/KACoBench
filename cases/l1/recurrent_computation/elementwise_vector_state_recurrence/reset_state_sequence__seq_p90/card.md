# reset_state_sequence__seq_p90

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Recurrent Computation`
- Problem: `elementwise_vector_state_recurrence`
- Semantic role: `reset_state_sequence`
- Public operation: `h_t[d,n] = a_t[d,n]*h_{t-1}[d,n] + u_t[d]*B_t[n]; y_t[d] = sum_n C_t[n]*h_t[d,n] + D[d]*x_t[d]`
- Tensor boundary: Score the elementwise/diagonal state recurrence over a full trajectory starting from h_0 = 0. State geometry is frozen from the checkpoint; the scored trajectory length is the actual effective unpadded HellaSwag context+choice scoring-sequence length. Two shapes cover the nearest-rank p10 and p90 observed lengths. The zero-state sequence needs no warm-up; no output or final state is stored.
- Shape: `{"d_inner": 5120, "d_state": 16, "scored_steps": 114, "seq_len": 114, "shape_id": "seq_p90", "warmup_len": 0}`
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

- Source profile: `RC-E01` (Mamba-1 selective recurrence, sequence from reset state)
- Source shape: `seq_p90`
