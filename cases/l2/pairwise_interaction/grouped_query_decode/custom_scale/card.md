# Prepared GQA decode — custom scale

Prepared current Q/K/V are appended to a coherent prior K/V cache, then grouped-query attention runs with an explicit checkpoint-defined nonstandard scale. Projection and normalization remain outside this mechanism core.
