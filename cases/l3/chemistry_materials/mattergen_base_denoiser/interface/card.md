# MatterGen base / GemNetTDenoiser.forward interface

Slot C2 is limited to one complete `GemNetTDenoiser.forward` call. The exact
local-only loader is fixed to MatterGen v1.0.3 source revision
`842ffe735f7d06cec89d56aa23d9f001e1124b30` and checkpoint revision
`ea430eab64b80855029c2941b9fda15f245a771a`. It resolves the full denoiser as
`MatterGenCheckpointInfo -> CrystalGenerator.model -> diffusion_module.model`;
it does not run crystal generation.

The tensor-only boundary is the eight-crystal official `ChemGraph` batch plus
the timestep. The candidate carrier contains only the complete `pos`, `cell`,
and 101-class `atomic_numbers` model heads. Synthetic tensors exercise this
interface only and are not benchmark content.

The public self-check uses the independently captured sampler state at iteration
300. Official grading uses the frozen states at iterations 100, 500, and 900.
For every state, relative L2 error is computed separately for all three output
heads. The largest head error is reported directly as `relative_metric_error` and
must remain within the benchmark-wide 1% limit. For a passing candidate, the
speed score is baseline latency divided by candidate latency.
