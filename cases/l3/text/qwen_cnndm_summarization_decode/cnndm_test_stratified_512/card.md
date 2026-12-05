# Qwen 1.8B CNN/DailyMail summarization — decode

This case uses a fixed minimal article-summary instruction, greedy generation, a strict sample-id/text carrier and newline-aware rouge-score 0.1.2 ROUGE-Lsum. Reference summaries remain external and trusted-only.

Pristine reference prefill supplies the official Qwen state, and candidate decode applies every
subsequent generated step while returning the updated official state. Formal decode timing sums all
steps.
