# bidirectional_mha / postnorm_source

**Level** L2 · **Family** pairwise_interaction · **Operation** `bidirectional_mha`

raw post-norm BERT layer hidden states through three independent biased Q/K/V projections, bidirectional attention and the biased attention output projection; output before dropout, residual addition and post-attention LayerNorm. Formal scoring uses FP32 tensors captured from real B1 DNABERT forwards at eligible layers 0/6/11. The public proxy is ABI-only.

## T6 BGE reranker formal source

raw XLM-RoBERTa layer input through separate biased Q/K/V projections, padding-masked global bidirectional attention and biased attention.output.dense; output before dropout, residual addition and the first post-LayerNorm. T6 formal instances use FP32 tensors governed by the complete frozen L3 phase precision context from one source package whose shallow/middle/deep scoring inputs use eligible layers 0/12/23 and the same frozen TREC-COVID workload batch. They are scoring instances, not another input variant.
