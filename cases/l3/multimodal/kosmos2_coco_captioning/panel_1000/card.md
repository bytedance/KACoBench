# Kosmos-2 / COCO 2017 captioning

M1-2 uses the checkpoint model-card caption prompt
`<grounding>An image of`, the exact Kosmos2Processor, deterministic 64-token
generation, and the frozen 800-image COCO scoring panel. The worker receives only the
current processor tensors and returns bounded generated token IDs. Kosmos-2
decode/post-processing, all five official references, and pycocoevalcap 1.2
CIDEr remain trusted-evaluator-only for formal scoring.

Self-check uses the first 32 images of the public COCO train caption proxy,
all their reference captions, and the official processor. It reports CIDEr
separately from timing; the formal validation images are not exposed.
