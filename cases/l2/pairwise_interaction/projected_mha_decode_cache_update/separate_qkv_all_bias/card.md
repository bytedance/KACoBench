# projected_mha_decode_cache_update / separate_qkv_all_bias

**Level** L2 · **Family** pairwise_interaction · **Operation** `projected_mha_decode_cache_update`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it.

## Operation
Apply the checkpoint LayerNorm and Q/K/V projections to one current hidden token,
append the projected K/V to its prior cache from the same prefix trajectory, run
causal multi-head attention, and apply the checkpoint output projection. The scored
output concatenates the branch update and updated K/V cache.

## Input contract

- Formal geometry and dtype come from the verified materialized tensors; the case
  metadata does not restate them.
- One OPT-125M source package contains shallow/middle/deep scoring inputs at
  layers 0, 6 and 11. Each depth role has its complete, unsliced BF16 LayerNorm
  and attention-projection bundle.
- The current hidden state and prior K/V at every depth role come from replaying
  the same frozen LAMBADA prefix trajectory.
- Formal tools select an explicit depth role. Legacy layer, observation and seed
  indices are not an additional scoring or dataset-sampling dimension.
- A public handoff carries a separate ABI-only proxy and is never scored as a
  formal depth scoring input.

## Scoring
- **Reference dtype:** `bf16`
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.

The source-package result is the equal-weight mean across its available
shallow/middle/deep depth inputs. Multi-source aggregation remains a separate
harness concern.

## Freeze-v1 contract migration

This is the fully biased OPT separate-QKV contract. Existing materialized packages remain bound but must be audited against the complete frozen-L3 phase precision context.
