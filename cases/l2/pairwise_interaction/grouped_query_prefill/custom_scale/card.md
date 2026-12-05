# Prepared GQA prefill — custom scale

Prepared Q/K/V enter causal grouped-query attention with an explicit checkpoint-defined nonstandard scale. This variant isolates the scale contract while keeping the same mechanism-core boundary as `standard_scale`.
