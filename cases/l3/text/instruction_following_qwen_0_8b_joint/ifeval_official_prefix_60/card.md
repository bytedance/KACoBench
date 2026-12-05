# Qwen3.5-0.8B / IFEval panel — joint

This joint case is the composite execution phase for the same frozen 60-row IFEval panel,
checkpoint, BF16 precision, tokenizer, raw prompts, 1,024-token greedy budget, stopping rules and
official prompt-level strict-accuracy scorer used by the atomic phases. The candidate receives only
the current public prompt and completes prefill plus every decode step inside its isolated worker.
Its cache/state representation is private and never crosses the evaluator boundary; only the bounded
generated-token carrier is returned. Joint is an independently scored composite phase case.

Formal quality uses the first 60 rows of the official 541-row panel in physical
JSONL order, without selection based on model quality. The separate 25-prompt synthetic self-check
fixture and the timing inputs are unchanged.
