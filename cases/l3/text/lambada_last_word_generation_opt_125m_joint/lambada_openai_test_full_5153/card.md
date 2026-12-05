# OPT-125M / LAMBADA last-word generation — joint

This joint case runs the complete frozen LAMBADA context and greedy eight-token continuation in one
candidate-owned composite phase. The checkpoint, FP16 precision, tokenizer, prompt, stopping policy,
generated-ID carrier and normalized last-word exact match remain unchanged.
Self-check uses the first 128 of the 5,153 source examples; formal quality uses
the remaining 5,025. The three OPT phase cases share this same data split.
The candidate may use any private cache/state ABI inside its isolated worker; no cache crosses to the
trusted evaluator. Joint is an independently scored composite phase case.
