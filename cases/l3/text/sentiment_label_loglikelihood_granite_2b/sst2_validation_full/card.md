# Granite 3.2 2B Instruct / SST-2 label likelihood

This case binds the exact Granite causal-LM checkpoint and the complete frozen
SST-2 validation panel. The requested phase is label_loglikelihood and the
trusted metric is classification accuracy.

The runtime uses the minimal deterministic causal classification convention:
`Review: {text}\nSentiment:` followed by either ` negative` or ` positive`.
It compares final-position log probabilities of the two one-token labels,
breaks an exact tie in label-index order, and computes accuracy only in the
trusted reducer. The worker sees one current sentence and the two public
verbalizers; labels and future rows remain evaluator-only.

`SOLUTION.forward(case_input)` receives the tokenized prompt without either label
appended. It must return finite last-position vocabulary logits shaped
`[B, 1, V]`, where `V` is the checkpoint tokenizer vocabulary size. The trusted
reducer compares the two one-token verbalizers at that position.

No fixture is part of formal scoring.
