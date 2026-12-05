# M1-1 — DeepSeek-OCR / olmOCR-Bench

Formal scoring uses 21 pages: source-order positions 1, 6, and 12 within each
of the seven olmOCR-Bench categories. Each PDF page is rasterized to RGB at
144 DPI. The pinned DeepSeek-OCR model uses the official `Free OCR` prompt,
512×512 image settings, no cropping, and a limit of 2,048 new tokens.

Candidate code receives the current RGB page and prompt and returns bounded
UTF-8 markdown. Fact tests, category labels and sample identities remain in
the evaluator. The pinned `allenai/olmocr@f7cfe4c…` scorer runs the official
fact tests, including repeat detection, KaTeX and table parsing. The final score
is the unweighted mean of the seven category fact-pass rates.

Public self-check uses eight synthetic documents with their own required facts.
