# OPT-125M / LAMBADA last-word generation — decode

Self-check uses the first 128 source examples; formal quality uses the remaining
5,025. Both report normalized last-word exact match, using the selected candidate
phase and pristine reference continuation for the other phase.

This case binds `facebook/opt-125m` at revision
`27dcfa74d334bc871f3234de431e71c6eeba5dd6` to the 5,153-row source
`EleutherAI/lambada_openai` official test panel. This leaf is the decode phase
of the same workload as the sibling prefill leaf.

Pristine reference prefill produces the official OPT cache. Candidate decode
receives one generated token plus a snapshot rebuilt as the official cache
type, executes a real step, and returns logits plus the updated cache. Quality
uses candidate decode for every generated step under the unchanged greedy
eight-token budget. FP16, prompt, stopping policy, carrier, and normalized
last-word exact match are unchanged.
