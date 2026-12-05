# bidirectional_self_attention / plain_encode

**Level** L2 · **Family** pairwise_interaction · **Operation** `bidirectional_self_attention`

prepared per-head Q/K/V and broadcast additive padding bias at BertSelfAttention; output context immediately before the attention output projection. Formal scoring uses FP32 tensors captured from real B1 DNABERT forwards at eligible layers 0/6/11. The public proxy is ABI-only.

## H1 EXAONE Path formal source

prepared per-head Q/K/V from the fused biased QKV projection through global bidirectional scaled dot-product attention; output context immediately before the biased attention output projection. H1 formal instances use FP32 tensors governed by the complete frozen L3 phase precision context from one source package whose shallow/middle/deep scoring inputs use eligible stage-1 layers 0/6/11 and the same frozen PCam workload sample. They are additional scoring instances, not another input variant.

## T6 BGE reranker formal source

prepared per-head Q/K/V and broadcast additive padding bias at XLMRobertaSelfAttention; output merged context immediately before attention.output.dense. T6 formal instances use FP32 tensors governed by the complete frozen L3 phase precision context from one source package whose shallow/middle/deep scoring inputs use eligible layers 0/12/23 and the same frozen TREC-COVID workload batch. They are scoring instances, not another input variant.

## V4 DINOv2 formal source

prepared per-head Q/K/V from the three biased projections through non-causal global attention; output is per-head context before head merge and output projection. Formal scoring uses FP32 tensors governed by the complete frozen L3 phase precision context from one source package whose shallow/middle/deep scoring inputs use eligible layers 0/20/39 and the same frozen CIFAR-100 workload sample. Patch embedding and position interpolation remain handoff support. The public proxy is ABI-only.
