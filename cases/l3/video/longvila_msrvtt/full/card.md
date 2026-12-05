# VD1 — LongVILA 1.5B 256f / MSR-VTT 1K-A

Each video is decoded with PyAV 13.1.0 to RGB frames. Rounded evenly spaced indices select exactly 256 frames across the complete stream; short streams repeat indices deterministically. Official LongVILA image processing and conversation tokenization prepare the input for the fixed prompt: "Describe the video in one concise sentence."

The FP16 model generates greedily with a KV cache and at most 20 new tokens. The evaluator decodes the returned token IDs and computes pycocoevalcap 1.2 CIDEr against 20 reference captions per video.

Formal scoring uses 48 videos selected from the 1K-A test split, covering all 20 categories with proportional largest-remainder quotas and source-order prefixes. Public self-check uses the first 3 videos from the separate 128-video training proxy with the same generation and CIDEr scoring logic.
