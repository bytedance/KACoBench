# Granite 4.0 H-350M HotpotQA — prefill

This prefill case uses the frozen evidence-only prompt, greedy 32-token generation, a strict sample-id/text carrier, and trusted official-style normalized answer token F1. The external scoring leaves are never committed or mounted into the candidate worker.

The prefill ABI processes every prompt token and returns the complete official cache, but retains vocabulary logits only for the final prompt position: `logits` must have shape `[B, 1, V]`. Those logits select the first generated token; logits for earlier prompt positions are not part of this generation workload.

The frozen panel retains all 1,000 reviewed rows and is shared with the decode phase. The production runner processes the unchanged source order in deterministic micro-batches of at most 128 rows so the full panel does not become one invalid GPU tensor batch. Prefill is independently quality-gated, timed and scored.
