# Granite 4.0 H-350M HotpotQA — decode

This decode case uses the frozen evidence-only prompt, greedy 32-token generation, a strict sample-id/text carrier, and trusted official-style normalized answer token F1. The external scoring leaves are never committed or mounted into the candidate worker.

The reference prefill processes every prompt token and retains the complete official cache, but only its final-position vocabulary logits `[B, 1, V]` are needed to select the first generated token before candidate decode begins.

The frozen panel retains all 1,000 reviewed rows and is shared with the prefill phase. The production runner processes the unchanged source order in deterministic micro-batches of at most 128 rows so the full panel does not become one invalid GPU tensor batch. Decode is independently quality-gated, timed and scored.
