# Mistral 7B GSM8K — joint

This joint case runs the complete public fixed 8-shot prompt and greedy 256-token answer generation
inside one isolated candidate worker. The exact checkpoint, BF16 precision, tokenizer, 28-row final
panel, prompt, sampling/stopping rules, strict text carrier and final-number exact-match reducer remain
unchanged. The candidate owns its cache/state ABI and exports only bounded generated tokens. Joint is
an independently scored composite phase case.
