# A3 — SeamlessM4T v2 / FLEURS German→English speech

The case uses the pinned SeamlessM4T-v2-large checkpoint in FP32 and the first
320 rows of the prepared FLEURS German-to-English scoring panel in source order.
Public self-check uses 8 samples from the separate aligned training fixture.

The evaluator prepares 16 kHz German audio with the Seamless processor. The
candidate receives input features and an attention mask, generates English speech
with `max_new_tokens=256`, and returns a bounded finite waveform tensor. English
reference transcripts remain outside the candidate input.

The evaluator transcribes the generated audio with the pinned Whisper-large-v3
checkpoint in FP32, then computes corpus BLEU using sacreBLEU with `13a`
tokenization. The reported quality score is BLEU divided by 100.

The Whisper scorer uses a total decoder cap of 448 positions: four
decoder-start/forced-prefix positions plus `max_new_tokens=444`.
