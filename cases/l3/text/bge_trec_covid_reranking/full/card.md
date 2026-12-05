# bge-reranker-large / TREC-COVID reranking

This case binds BAAI/bge-reranker-large at the pinned revision to the
frozen top-100 TREC-COVID candidate pool. Of its 50 queries, the first 5 are public
self-check examples and the remaining 45 are used for formal quality. Query/document text and an
opaque pair index are worker-visible; qrels, document identities and relevance
grades remain trusted. The worker returns one finite scalar per pair and the
trusted reducer computes graded nDCG@10.

Self-check reports graded nDCG@10 on the public 500 query-document pairs.
Public quality is a development proxy, not a guarantee of passing formal quality.
