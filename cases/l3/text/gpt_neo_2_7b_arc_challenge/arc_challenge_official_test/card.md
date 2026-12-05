# GPT-Neo 2.7B ARC-Challenge — normalized choice likelihood

This case measures closed-book multiple-choice question answering with the
exact `EleutherAI/gpt-neo-2.7B` checkpoint at revision
`e24fa291132763e59f4a5422741b424fb5d59056`. Its single formal phase runs every
answer choice through the official causal-LM forward path in FP32.

The frozen dataset is `allenai/ai2_arc`, `ARC-Challenge` configuration, official
test split at revision `210d026faf9955653af8916fad021475a3f00453`. The
zero-shot protocol uses `acc_norm`: each summed continuation log-likelihood is
divided by the continuation's character length before selecting the answer.

The complete official test split is retained in its frozen source order. The
scoring cache is evaluator-only and the candidate receives only the current
unlabelled question and choices. An optional self-check may use only a disjoint
ARC-Challenge train fixture and never contributes to the formal score.
