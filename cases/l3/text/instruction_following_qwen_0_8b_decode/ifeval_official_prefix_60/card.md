# Qwen3.5-0.8B / IFEval panel — decode

This case binds the exact Qwen checkpoint and the first 60 rows
of the 541-row official IFEval panel, in physical JSONL order without
selection based on model quality.
The decode leaf starts from pristine reference prefill state and applies candidate decode
to every generated step after the first token. The state is rebuilt through the adapter for
the exact cache type returned by Qwen3.5's official forward; unknown layouts fail closed.
It is an independently scored phase case with its own baseline, speedup, and
official prompt-level strict-accuracy quality gate.
The input leaf contains only the current prompt; instruction identifiers and
checker arguments remain in the evaluator-only reference leaf.

The worker receives the official raw prompt with no chat template and uses
deterministic greedy generation capped at 1,024 new tokens. It returns only the
sample id and response text. The trusted evaluator loads the Google Research checker source at revision
`1eb8bb0cbe5fd9072311ae3fd760e3644fee690b`; instruction ids and kwargs never
cross the worker boundary.

The separate 25-prompt synthetic self-check fixture does not participate in
formal scoring. Timing uses the separate timing inputs.
