# gelu_feed_forward / exact_gelu

**Level** L2 · **Family** positionwise_channel_transform · **Operation** `gelu_feed_forward`

Two complete source affine projections with their checkpoint-native bias layout and `exact` between them. Normalization and residual addition remain outside this module boundary. Source packages: B1, V3, T6, A1, C1, H1, E1.

`MATERIALIZATION_REQUIRED`: the compact deterministic tensor is public ABI input only. Formal packages preserve each source's complete weights, real activation, geometry, and frozen-L3 precision context.
