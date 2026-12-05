# Prepared GQA decode — standard scale

Prepared current Q/K/V are appended to a coherent prior K/V cache, then a one-token grouped-query attention step runs with `1/sqrt(head_dim)`. The scored output contains context and the updated cache.
