# ERNIE 4.5 0.3B NTREX English→Chinese — prefill

This case uses a fixed minimal translation instruction, greedy generation, a strict sample-id/text carrier and sacrebleu 2.5.1 chrF++ (character order 6, word order 2, beta 2). References remain external and trusted-only.

This leaf runs candidate prefill over the complete prompt and passes its official-forward cache
snapshot to pristine reference decode. It is independently quality-gated, timed, and scored.

For this prefill case, both self-check and the official grader use an eager
baseline for timing and quality. Quality evaluation uses math SDPA for both
baseline and candidate. Candidates may still use compilation; the 1% relative
task-metric error limit is unchanged.
