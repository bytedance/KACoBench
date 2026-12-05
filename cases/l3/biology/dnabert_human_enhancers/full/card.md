# DNABERT DNA_bert_3 / human enhancers

B1 converts each 500-base DNA sequence to overlapping 3-mers, then uses the
pinned DNA_bert_3 checkpoint's BertTokenizer with case preserved. The model runs
in FP32 and returns the final hidden layer's 768-dimensional CLS embedding.

The evaluator normalizes embeddings and applies cosine kNN with k=20 and
temperature=0.07, reporting binary Matthews correlation coefficient (MCC).
Formal scoring uses all 20,843 training-bank sequences and 6,948 test sequences;
labels remain outside candidate inputs.

Public self-check uses separate bank and query prefixes from the training split:
128 bank sequences and 128 query sequences per class, without overlap.
