# V1 — DeepSeek-VL 1.3B base / OCRBench v1

The formal panel contains 200 image/question pairs: the first 20% of rows within
each of the ten official OCRBench question types, preserving source order.
The candidate receives only the current image and question through the pinned
DeepSeek-VL processor. Greedy generation returns token IDs, with a maximum of
128 new tokens; the evaluator decodes them for scoring.

Accepted answers and dataset/question-type routing remain in the evaluator.
Scoring uses the official substring matching rule, including the HME100k
no-space branch. Score normalization divides matched answers by 1,000.

Public self-check uses six examples from a separate generated OCR fixture.
Its answers provide development feedback and are not used for formal grading.
