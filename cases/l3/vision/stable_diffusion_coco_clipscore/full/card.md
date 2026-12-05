# V5 — Stable Diffusion v1.4 / COCO CLIPScore

The candidate receives the current COCO caption and a precomputed latent tensor, never the evaluator-only generation seed. Latents are deterministically generated off-worker from the frozen per-row seed. StableDiffusionPipeline uses fixed 512×512, 50-step, guidance-7.5 generation and returns a bounded RGB PNG primitive carrier.

The trusted scorer uses `openai/clip-vit-large-patch14` at revision `32bd64288804d66eefd0ccbe215aa642df71cc41`. It normalizes the image and text embeddings, clamps their cosine similarity at zero, and averages the resulting CLIPScore over 256 COCO val2017 captions. The benchmark score is this mean divided by 100.

Public self-check uses the first 8 captions from the separate COCO train2017 proxy, with the same generation and scoring logic.
