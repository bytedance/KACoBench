# EXAONE 4.0 1.2B HumanEval — joint

This joint case wraps the official function prompt in the checkpoint's non-thinking chat template and executes greedy program generation inside
one isolated candidate worker using the frozen checkpoint, BF16 precision, tokenizer, 156-task final
panel and generation rules. The response must contain the complete Python program; a Markdown
Python code fence is removed before execution. Its cache/state ABI is private. Only bounded generated text reaches the
trusted evaluator, which retains the official tests and separate executor. Joint is
an independently scored composite phase case.
