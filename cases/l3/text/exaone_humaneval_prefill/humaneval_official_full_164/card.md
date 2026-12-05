# EXAONE 4.0 1.2B HumanEval — prefill

This case wraps the official function prompt in the checkpoint's non-thinking chat template and uses greedy one-sample generation. The response must contain the complete Python program; a Markdown Python code fence is removed before execution. The trusted scorer sends the program and unchanged official tests to the pinned HumanEval executor at revision `6d43fb9`, in a separate one-shot process under the configured containment.

Candidate prefill runs the complete function prompt and returns first-token logits plus the exact
official EXAONE state; pristine reference decode completes the program. This leaf is independently
quality-gated, timed and scored.
