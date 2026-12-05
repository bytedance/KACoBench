# Recurrent Computation / elementwise_vector_state_recurrence

This problem contains the formal KACo L1 Cases listed below.
Each Case binds one source-backed concrete shape to one complete joint
numerical and structural generation contract. Source profiles are
provenance only and are not a public hierarchy or scoring level.

- `accumulated_state_step__sequence_len24` — Mamba-1 selective recurrence, single step from accumulated state — sequence_len24
- `reset_state_sequence__seq_p10` — Mamba-1 selective recurrence, sequence from reset state — seq_p10
- `reset_state_sequence__seq_p90` — Mamba-1 selective recurrence, sequence from reset state — seq_p90

The shared evaluator protocol decides how many seeds to run and how to
aggregate them; this problem directory declares no sampling count.
