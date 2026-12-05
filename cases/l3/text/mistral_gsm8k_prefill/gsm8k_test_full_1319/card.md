# Mistral 7B GSM8K — prefill

This case reuses KACo's existing public fixed 8-shot GSM8K prompt and final-number exact-match reducer, with greedy 256-token generation and a strict sample-id/text carrier. The combined processed cache is split inside the trusted evaluator; only the current prompt reaches the worker.

Candidate prefill runs the complete 8-shot prompt and returns first-token logits plus Mistral's
official cache; pristine reference decode completes quality generation. This leaf is independently
quality-gated, timed and scored, and retains BF16 and every existing generation rule.
