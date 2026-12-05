# Qwen 1.8B CNN/DailyMail summarization — joint

This joint case runs the complete article prompt and greedy 256-token summarization inside one
isolated candidate worker. The exact remote-code checkpoint, BF16 precision, tokenizer, frozen
512-row panel, prompt, stopping policy, strict text carrier and newline-aware ROUGE-Lsum scorer remain
unchanged. Internal cache/state is candidate-private and is never serialized across the evaluator
boundary. Joint is an independently scored composite phase case.
