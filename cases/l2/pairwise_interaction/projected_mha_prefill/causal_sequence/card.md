# projected_mha_prefill / causal_sequence

**Level** L2 · **Family** pairwise_interaction · **Operation** `projected_mha_prefill`

## Operation

Apply the checkpoint attention LayerNorm, bias-aware separate Q/K/V projections,
causal MHA, and checkpoint output projection to one real prompt-prefill hidden
sequence. The output is the branch update before residual addition.

## Formal input contract

- The exact checkpoint is `facebook/opt-125m` at revision
  `27dcfa74d334bc871f3234de431e71c6eeba5dd6`.
- Eligible self-attention ranks/model layers are selected at 0, 6, and 11.
- The selected source owns one package whose shallow/middle/deep scoring inputs
  use eligible layers 0/6/11 from the same frozen LAMBADA workload sample.
  Q/K/V hooks from that forward prove the projection boundary and joint
  trajectory.
- Learned attention tensors live under their depth roles in the source package;
  cross-variant reuse is represented by content hashes rather than another
  package or observation dimension.
- Geometry comes from the verified tensors and manifest, not `meta.parameters`.
- The public handoff is an independent ABI proxy and is never a formal depth
  scoring input.

## Scoring

- **Reference dtype:** `bf16`
- **Quality gate (hard):** `output_cosine ≥ 0.95` and `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`.
