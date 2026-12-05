# speech_downsampling__encoder_frames_p90

This is one formal KACo L1 Case. Its shape is inseparable from the joint
numerical and structural contract committed in `meta.json`.

- Family: `Convolution`
- Problem: `regular_convolution`
- Semantic role: `speech_downsampling`
- Public operation: `Y[co] = sum_{ci,j} W[co,ci,j] * Xpad[ci, stride*.+j] (regular cross-channel convolution; groups=1)`
- Tensor boundary: post-LayerNorm speech-encoder adapter hidden X[B,1024,T] and fixed W[2048,1024,8] into Conv1d stride 8 pad 4; the following GLU is outside the public operation
- Shape: `{"batch": 1, "channels": 1024, "length": 1100, "percentile": "p90", "sample_length": 352320, "shape_id": "encoder_frames_p90"}`
- Dtype: `float32`
- Fixed/build-time operands: `weight, bias, spatial_rank, conv_spec`
- Runtime operands: `x`

## Contract and evidence

`meta.json` is normative for the complete operand distributions, normalization,
sharing/occupancy/index/trajectory relations, resolved generator parameters,
and shape and numerical-property evidence. The Case generator is
`kacobench.inputs.l1.case_generator.materialize_case_input(case_meta, seed)`; one
caller-supplied seed produces one complete public payload.

The Case does not define how many seeds a shared evaluator uses or how results
from multiple executions are aggregated.

## Provenance

- Source profile: `CV-R01` (Seamless speech sequence downsampling convolution)
- Source shape: `encoder_frames_p90`
