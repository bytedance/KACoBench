# Agent Interface

This document describes the public solver workspace and the `SOLUTION` ABI used
by all three levels.

## Case structure

Cases live under `cases/<level>/<family>/<problem_id>/<case_id>/`.
Use the [case tree](../cases/) or `rg --files cases` to find an exact path.

- **Level:** L1 generated operators, L2 captured modules, or L3 model execution phases.
- **Family:** a group of related problems used in score aggregation.
- **Problem:** an operation or workload contract.
- **Case:** one required scoring row within a problem.

The active tree contains 67 L1, 92 L2 and 44 L3 cases. Each leaf enters the score
once; L1 seeds and L2 source/depth inputs are folded within that case. In L3,
`prefill`, `decode`, `joint` or `full` is part of the problem identity.

L2 groups cases by data dependency and state update. Mechanism cores, architecture
modules and composite blocks are computation boundaries, not extra score levels.
A larger module can expose opportunities such as projection reuse, normalization
fusion, cache updates or scheduling across branches. Its card defines the exact
input and scored output; the directory hierarchy does not imply nesting of those
computations.

## Public workspace

Use `kaco agent run` or `kaco agent batch` to construct the workspace automatically.
Keep run directories outside the repository and give the solver only its generated
workspace. Each batch case gets an independent agent session and solution.

A normal workspace contains:

```text
card.md
README_SOLVER.md  # how to submit and self-check
spec.json
self_check.py
proxy_input.pt    # public self-check input (L1/L2)
kacobench/        # public runtime subset needed by the self-check
solution.py       # written by the agent
```

It does not contain author-side `meta.json`, private seeds, scoring references, hidden datasets,
or the grader. `card.md` is the human-readable contract. `spec.json` is its machine-readable,
answer-free companion.

## Solution ABI

`solution.py` must expose one module-level `SOLUTION` class:

```python
class MySolution:
    solution_id = "my_solution"

    def __init__(self, case_context):
        # Untimed setup: inspect public metadata and the supplied case input,
        # quantize or pack weights, compile kernels, and build caches.
        pass

    def forward(self, case_input):
        # Timed execution. Return exactly the structure required by card.md.
        raise NotImplementedError


SOLUTION = MySolution
```

`__init__()` receives `{"meta": <public metadata>, "case_input": <candidate-owned input>}` and is
outside the steady-state timer. Candidate import, construction, and the first execution are still
bounded by the preparation timeout. `forward()` receives the same public input structure described in
the card; its output structure and shapes are part of the contract. For L1, the card's
reference dtype is informational: FP16, BF16, FP32 and FP64 output tensors are accepted.

The evaluator maintains a storage-independent reference input. Candidate mutation can therefore
only affect the candidate's copy, not the reference result.

### L1 input visibility

L1 separates fixed build operands from runtime operands:

| Operation | `__init__()` receives | `forward()` receives |
| --- | --- | --- |
| Dense GEMM | fixed `B` | runtime `A` |
| Batched GEMM | product kind and head-sharing geometry | left and compact physical-right operands |
| Grouped GEMM | group/role descriptors and fixed `B_e` | matching descriptors and runtime `A_e` |
| Indexed operations | no tensor/relation operand | values and the complete public relation |
| Convolution | kernel, optional bias and geometry | runtime feature tensor |
| Elementwise/direct recurrence | fixed skip `D` | incoming state and time-varying operands |
| Corrective recurrence | no fixed tensor | incoming state and `q/k/v/alpha/beta` operands |

Recurrent cases return both the output and the new state. Each L1 card has an Operation
section with symbol notes, lists the fixed fields passed to `__init__()`, and specifies input
shapes and dtypes and the output shape; see [L1 input generation](#l1-input-generation)
for generator configuration and source records. Quality and timing follow the shared
[scoring rules](scoring_rationale.md).

## L1 input generation

L1 generates input tensors directly, using shapes and structural constraints
informed by real models. It does not load model checkpoints or capture activations.
Numerical distribution parameters and reroll counts are benchmark design choices,
not measured checkpoint statistics. Component seeds make generation repeatable
without depending on unrelated random draws.

Each case's `card.md` describes the operation and public interface; its `meta.json`
records the resolved shape, dtype, generator parameters and provenance. The
generator reads these parameters directly from the case metadata. Implementations are in
[`kacobench/inputs/l1/`](../kacobench/inputs/l1/), with the shared entry point
`case_generator.materialize_case_input(case_meta, seed)`.

## Self-check

Inside the workspace, run:

```bash
python self_check.py solution.py
```

Self-check reports whether the solution runs, passes its public quality gate and
has a measurable speedup. The agent may call it repeatedly; see the
[run workflow](tutorial.md#6-run-one-case) for best-solution selection.

- L1 publishes one generated proxy and its INT8 relative-L2 reference.
- L2 publishes a separate materialized self-check panel and its capped INT8 relative-L2 reference.
- L3 uses small public workload panels that exercise the same operation phase and output protocol
  as the grader, while the final downstream examples remain private.

Public inputs are intentionally not identical to grading inputs. A solution must handle the shape,
length, batch, padding, or state variation admitted by the card rather than specialize to one
self-check instance.

## Official grade

The solution must compute from the supplied input; cached answers, constants and
input-independent outputs are invalid. The grader may vary inputs within the case
contract to detect shortcuts.

The case card defines workload-specific outputs. Quality gates, timing and score
aggregation are described in [scoring](scoring_rationale.md). For standalone grading,
see the [standalone grading instructions](tutorial.md#9-grade-existing-solutions); do not expose the
official grader as a solver tool.

For deployment and isolation requirements, see the
[tutorial](tutorial.md#isolation-boundaries).
