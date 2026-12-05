# Mistral 7B GSM8K — decode

This case reuses KACo's existing public fixed 8-shot GSM8K prompt and final-number exact-match reducer, with greedy 256-token generation and a strict sample-id/text carrier. The combined processed cache is split inside the trusted evaluator; only the current prompt reaches the worker.

Pristine reference prefill supplies the official Mistral cache and candidate decode executes every
subsequent generated step, returning updated official state. Formal decode time is cumulative across
all steps and the frozen panel; this phase case is scored independently.
