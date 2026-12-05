# ERNIE 4.5 0.3B NTREX English→Chinese — joint

This joint case performs the complete frozen English prompt and greedy Chinese generation inside one
isolated candidate worker. The exact checkpoint, BF16 precision, tokenizer, all 1,997 NTREX rows,
generation and stopping rules, strict text carrier and sacrebleu 2.5.1 chrF++ scorer are unchanged.
The candidate may choose a private cache/state ABI; no cache is exported to the evaluator. Joint is
an independently scored composite phase case.
