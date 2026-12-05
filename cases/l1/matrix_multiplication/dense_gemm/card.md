# Matrix Multiplication / dense_gemm

This problem contains the formal KACo L1 Cases listed below.
Each Case binds one source-backed concrete shape to one complete joint
numerical and structural generation contract. Source profiles are
provenance only and are not a public hierarchy or scoring level.

- `ffn_output_projection__internimage_stage0_modal_area` — InternImage post-GELU FFN output projection — internimage_stage0_modal_area
- `ffn_output_projection__internimage_stage3_modal_area` — InternImage post-GELU FFN output projection — internimage_stage3_modal_area
- `kv_projection__batch1_decode` — Mistral K/V projection decode — batch1_decode
- `kv_projection__gsm8k_p10_prefill` — Mistral K/V projection prefill — gsm8k_p10_prefill
- `kv_projection__gsm8k_p90_prefill` — Mistral K/V projection prefill — gsm8k_p90_prefill
- `q_projection__batch1_decode` — Mistral Q projection decode — batch1_decode
- `q_projection__gsm8k_p10_prefill` — Mistral Q projection prefill — gsm8k_p10_prefill
- `q_projection__gsm8k_p90_prefill` — Mistral Q projection prefill — gsm8k_p90_prefill
- `shared_expert_down__batch1_shared_down` — DeepSeek-OCR shared-expert down — batch1_shared_down
- `shared_expert_gate_up__batch1_shared_gate_or_up` — DeepSeek-OCR shared-expert gate/up — batch1_shared_gate_or_up

The shared evaluator protocol decides how many seeds to run and how to
aggregate them; this problem directory declares no sampling count.
