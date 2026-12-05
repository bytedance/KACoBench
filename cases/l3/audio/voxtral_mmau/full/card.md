# A2 — Voxtral Mini / MMAU test-mini

The case uses the pinned Voxtral-Mini-3B-2507 checkpoint in BF16. Formal scoring
uses 270 MMAU test-mini samples: the first 90 source-order rows from each of
speech, sound, and music.

The evaluator prepares audio, question, and answer choices through the official
Tekken processor and `AutoProcessor.apply_chat_template`, using a fixed
exact-choice prompt. The candidate receives input IDs, attention mask, and audio
features, and returns generated token IDs including the prompt prefix. Generation
is greedy and limited to 32 new tokens.

The evaluator decodes the answer and applies the pinned official MMAU lowercase
Unicode word-token-set matcher, reporting overall accuracy and speech/sound/music
components. Answers remain outside the candidate input.

Public self-check uses 24 separate test-mini samples outside the formal panel:
the first 8 available source-order rows from each of speech, sound, and music.
