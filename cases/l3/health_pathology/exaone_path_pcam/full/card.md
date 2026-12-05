# H1 — EXAONE Path 2.0 / PCAM

The pinned model embeds one RGB patch at a time. Formal scoring uses 9,000
reference-bank images and 1,700 test images, selected as class-balanced prefixes
in the prepared source order. Labels remain in the trusted evaluator, which
computes the temperature-weighted 20-NN positive-class score and AUROC.

Images are converted to RGB, resized to 256×256 with bicubic interpolation,
and converted to CHW tensors in `[0,1]`. Inputs are cast to BF16 and passed to
`model_first_stg` under CUDA BF16 autocast; checkpoint parameters remain FP32.
The evaluator L2-normalizes the returned 768-dimensional embedding before scoring.
Public self-check uses disjoint bank and query subsets from the training split.
