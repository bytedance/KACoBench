# V3 — InternImage-T + UPerNet / ADE20K

Formal grading uses all 2,000 ADE20K validation images. Public quality self-check
uses the first 16 images from the separate 128-image train proxy. Public timing
uses its first image, with output checks on the first three images.

The candidate receives the current image after keep-ratio resize to fit
`(2048, 512)`, alignment to multiples of 32 and ImageNet RGB normalization.
The pinned InternImage-T/UPerNet model runs in FP32. Logits are resized to the
original image size before argmax, producing an integer `[1, H, W]` label map
with class indices 0–149.

Masks remain in the evaluator. It ignores ADE20K label 0, maps labels 1–150 to
indices 0–149, and computes dataset-level mIoU over classes with nonzero union.
The DCNv3 extension and runtime compatibility setup are required for inference.
