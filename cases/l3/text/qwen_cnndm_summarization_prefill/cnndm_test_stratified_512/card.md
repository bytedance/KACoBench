# Qwen 1.8B CNN/DailyMail summarization — prefill

This case uses a fixed minimal article-summary instruction, greedy generation, a strict sample-id/text carrier and newline-aware rouge-score 0.1.2 ROUGE-Lsum. Reference summaries remain external and trusted-only.

Candidate prefill runs the complete frozen article prompt and snapshots the cache type returned by
Qwen's official remote-code forward; pristine reference decode completes quality generation. This
leaf is independently quality-gated, timed, and scored from its sibling phase cases.
