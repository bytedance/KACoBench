# ProtGPT2 / Swiss-Prot continuation perplexity

Slot B3 binds nferruz/ProtGPT2 at the pinned revision to
the frozen 1,000-row Swiss-Prot 2026_02 continuation panel. The tokenizer
contract fixes exact prefix/continuation BPE boundaries, a 512-token cap, and
terminal EOS participation. The trusted metric is corpus continuation
perplexity: exp(total continuation token NLL / total continuation tokens).

The trusted evaluator joins the current prefix and continuation and applies the
exact ProtGPT2 tokenizer. The worker receives only opaque token IDs for that
current sample plus the continuation boundary, and returns total continuation
NLL and token count. It never receives decoded reference text, accessions,
panel order, or future rows. The trusted reducer computes
`exp(sum(nll) / sum(tokens))`; terminal EOS is included.

The independent 32-row fixture is used only for public self-check and is
excluded from formal scoring. The reference model runs in FP32.
