# ERNIE 4.5 0.3B NTREX English→Chinese — decode

This case uses a fixed minimal translation instruction, greedy generation, a strict sample-id/text carrier and sacrebleu 2.5.1 chrF++ (character order 6, word order 2, beta 2). References remain external and trusted-only.

This leaf starts from pristine reference prefill and applies candidate decode to every generated
step after the first token, rebuilding only the exact cache type returned by the official forward.
It is independently quality-gated, timed, and scored. Formal decode cost accumulates all steps.
