# Granite 4.0 H-350M HotpotQA — joint

This joint case is a complete evidence-only prompt plus greedy 32-token answer generation under the
existing checkpoint, BF16 precision, tokenizer, 1,000-row panel and trusted normalized answer-token
F1. The public prompt enters one isolated candidate worker, which owns prefill, decode and any private
hybrid cache representation. Only the bounded sample-id/generated-text carrier returns; evaluator-only
answers never cross. Joint is an independently scored composite phase case with its own baseline,
quality gate and speedup.
