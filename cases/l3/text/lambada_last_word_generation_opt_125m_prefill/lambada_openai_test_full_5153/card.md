# OPT-125M / LAMBADA last-word generation — prefill

Self-check uses the first 128 source examples; formal quality uses the remaining
5,025. Both report normalized last-word exact match, using the selected candidate
phase and pristine reference continuation for the other phase.

This case binds `facebook/opt-125m` at revision
`27dcfa74d334bc871f3234de431e71c6eeba5dd6` to the 5,153-row source
`EleutherAI/lambada_openai` official test panel. This leaf is an independently
scored prefill phase case with its own baseline, quality gate, and speedup.

Prefill runs the complete frozen context through the official OPT forward with
`use_cache=True`, returns the first-token logits and snapshots the exact cache
object produced by that forward. Quality continues with pristine reference
decode under the unchanged greedy eight-token budget. FP16, the prompt,
sampling/stopping policy, generated-ID carrier, and normalized last-word exact
match are unchanged.
