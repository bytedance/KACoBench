# Matrix Multiplication / batched_gemm

This problem contains the formal KACo L1 Cases listed below.
Each Case binds one source-backed concrete shape to one complete joint
numerical and structural generation contract. Source profiles are
provenance only and are not a public hierarchy or scoring level.

- `normalized_qk_scores__exaone_p10_decode` — EXAONE QK-norm GQA scores decode — exaone_p10_decode
- `normalized_qk_scores__exaone_p10_prefill` — EXAONE QK-norm GQA scores prefill — exaone_p10_prefill
- `normalized_qk_scores__exaone_p90_decode` — EXAONE QK-norm GQA scores decode — exaone_p90_decode
- `normalized_qk_scores__exaone_p90_prefill` — EXAONE QK-norm GQA scores prefill — exaone_p90_prefill
- `pv_context__gpt_neo_p10_prefill` — GPT-Neo MHA PV context prefill — gpt_neo_p10_prefill
- `pv_context__gpt_neo_p90_prefill` — GPT-Neo MHA PV context prefill — gpt_neo_p90_prefill
- `pv_context__gsm8k_p10_decode` — Mistral GQA PV context decode — gsm8k_p10_decode
- `pv_context__gsm8k_p10_prefill` — Mistral GQA PV context prefill — gsm8k_p10_prefill
- `pv_context__gsm8k_p90_decode` — Mistral GQA PV context decode — gsm8k_p90_decode
- `pv_context__gsm8k_p90_prefill` — Mistral GQA PV context prefill — gsm8k_p90_prefill
- `pv_context__qwen_cnndm_p10_decode` — Qwen MHA PV context decode — qwen_cnndm_p10_decode
- `pv_context__qwen_cnndm_p90_decode` — Qwen MHA PV context decode — qwen_cnndm_p90_decode
- `qk_scores__gpt_neo_p10_prefill` — GPT-Neo MHA QK scores prefill — gpt_neo_p10_prefill
- `qk_scores__gpt_neo_p90_prefill` — GPT-Neo MHA QK scores prefill — gpt_neo_p90_prefill
- `qk_scores__gsm8k_p10_decode` — Mistral GQA QK scores decode — gsm8k_p10_decode
- `qk_scores__gsm8k_p10_prefill` — Mistral GQA QK scores prefill — gsm8k_p10_prefill
- `qk_scores__gsm8k_p90_decode` — Mistral GQA QK scores decode — gsm8k_p90_decode
- `qk_scores__gsm8k_p90_prefill` — Mistral GQA QK scores prefill — gsm8k_p90_prefill
- `qk_scores__qwen_cnndm_p10_decode` — Qwen MHA QK scores decode — qwen_cnndm_p10_decode
- `qk_scores__qwen_cnndm_p90_decode` — Qwen MHA QK scores decode — qwen_cnndm_p90_decode

The shared evaluator protocol decides how many seeds to run and how to
aggregate them; this problem directory declares no sampling count.
