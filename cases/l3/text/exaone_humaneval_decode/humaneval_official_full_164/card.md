# EXAONE 4.0 1.2B HumanEval — decode

This case wraps the official function prompt in the checkpoint's non-thinking chat template and uses greedy one-sample generation. The response must contain the complete Python program; a Markdown Python code fence is removed before execution. The trusted scorer sends the program and unchanged official tests to the pinned HumanEval executor at revision `6d43fb9`, in a separate one-shot process under the configured containment.

Pristine reference prefill supplies the official EXAONE state and candidate decode runs every
subsequent generated step. Formal decode timing sums all steps; this leaf is independently
quality-gated, timed and scored, and changes neither HumanEval semantics nor its trusted executor.
