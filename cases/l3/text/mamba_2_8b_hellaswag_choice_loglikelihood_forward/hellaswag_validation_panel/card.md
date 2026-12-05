# Mamba 2.8B HellaSwag — choice log-likelihood forward

This case measures situational commonsense multiple-choice reasoning with the
exact `state-spaces/mamba-2.8b` checkpoint at revision
`e886be8192cbb383b01559a3877dfd5e6bfb3e55`. The single formal phase is
`choice_loglikelihood_forward`; it runs the complete prompt plus every candidate
continuation through the native `mamba_ssm` causal-LM path in FP16.

The frozen dataset is `Rowan/hellaswag` official validation at revision
`218ec52e09a7e7462a5400043bb9a69a41d06b76`. The zero-shot protocol uses
`acc_norm`: each summed continuation log-likelihood is divided by the
continuation's character length before selecting the answer. The separately
pinned `EleutherAI/gpt-neox-20b` tokenizer is a processor, not a candidate
roster member.

The formal panel uses all 10,042 validation rows in source order.
The scoring cache is evaluator-only; the candidate receives only the current
unlabelled prompt and choices. The optional self-check uses the first 128 rows
of the pinned official HellaSwag train split, runs the same complete
`choice_loglikelihood_forward` and `acc_norm` protocol, and remains outside the
formal score. It shares no rows with the validation scoring panel.
