# Whisper large-v3 / LibriSpeech test-clean

Slot A1 uses openai/whisper-large-v3 at the pinned revision in FP16. Formal
scoring uses the first 500 of the 2,620 LibriSpeech test-clean utterances in
physical source order. The phase is seq2seq_generate, and the quality metric is
uppercase-space-normalized micro corpus WER.

The evaluator joins the prepared input, reference and audio manifests, decodes
the current FLAC, and applies the Whisper large-v3 processor at 16 kHz. The
worker receives current input features and fixed English/transcribe greedy
generation parameters, and returns bounded token ids. The evaluator decodes
those ids and computes WER against transcripts that remain outside the worker.

The decoder has a total cap of 448 positions: four decoder-start/forced-prefix
positions plus `max_new_tokens=444`.

Public self-check uses 16 utterances from the separate train.100 proxy;
these samples do not enter formal scoring.
