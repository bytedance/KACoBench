# Octo-Base BridgeData action-chunk fidelity

R1 measures the numerical fidelity of the real Octo-Base policy forward on
observations from Octo v0.1.0's bundled BridgeData debug fixture. It does not
run SIMPLER, SAPIEN, ManiSkill or Vulkan, and it does not claim manipulation
success. The exact checkpoint remains
`rail-berkeley/octo-base@39d6c88fdbbcf6f841481a7d732f68c612d04609`.

The authoring path uses the official v0.1.0 Bridge standardization and the
checkpoint's dataset statistics: two observation frames, a 256×256 primary
image, official 128×128 wrist padding, eight-dimensional proprioception,
timestep and pad masks, plus the exact T5-base tokenizer with a 16-token cap.
The 25 real episodes are partitioned before window selection. Twenty episodes
provide 16 deterministically hash-ordered windows per instruction class (64
scoring inputs); five disjoint episodes provide four per class (16 optional
self-check inputs). The full dataset and selection record remain Git-external.

For each input, pristine Octo and the evaluated implementation use
four deterministic PRNG keys per example, `argmax=False`, horizon 4 and action
dimension 7. The public
input and evaluator-only pristine output are separate dense NPZ artifacts,
loaded with `allow_pickle=False`. The scorer computes relative L2 error over
seed, horizon and action dimension in checkpoint-normalized action space within
each instruction class, then macro-averages the four class errors. Human actions are not treated as
the unique correct answer.

## Submission interface

This case uses the standard `solution.py` contract, but runs it in the dedicated
Octo JAX environment. `__init__(case_context)` receives the loaded Octo model at
`case_context["case_input"]["module"]`; model loading and construction are untimed.
Each timed `forward(case_input)` call receives:

- `module`: the loaded Octo model available to the candidate;
- `observation` and `task`: one official Octo policy input;
- `seed`: the public JAX PRNG seed for this call;
- `argmax`: always `False`.

`forward()` must return finite FP32 actions shaped `[1, 4, 7]` or `[4, 7]`.
Each `forward()` receives only its current seed. Both panels use the published
seed recipe with seed root 1111 and panel size, producing a distinct seed for
every call and separate seeds for the 16-example and 64-example panels.
The self-check uses the disjoint 16-example fixture panel
and reports its relative L2 error and speed; the formal grader uses the separate
64-example panel. Quality passes when the
macro relative L2 error, reported directly as `relative_metric_error`, is at most 1%.
For a passing candidate, the speed score is baseline latency divided by candidate latency.

The self-check fixture and its reference are public proxy data. The formal
reference remains evaluator-only. The trusted evaluator launches a separate
JAX worker under nsjail and the dedicated `kacograder` UID. The worker receives only public tensors,
checkpoint/source paths, the public tokenizer cache and seeds over a bounded
no-pickle safetensors socket; it returns only the finite FP32 action tensor.
The worker freezes XLA deterministic GPU operations and disables runtime
autotuning so fixed-key pristine outputs are reproducible across processes.
The reference stays in the evaluator process. The evaluator shuts down the worker
before computing relative L2, and fail-closes unless the post-worker grading-UID
process sweep is empty.
