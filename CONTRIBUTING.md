# Contributing to KACoBench

Thanks for your interest in contributing! This document explains how to propose changes.

## What we welcome

- **New benchmark cases**: follow the existing L1/L2/L3 case format, including a problem definition, public inputs, and an explicit quality constraint.
- **Harness improvements**: bug fixes, performance improvements, and better self-check / evaluator tooling.
- **Documentation fixes**.

## What we do not accept

- Changes to held-out evaluation inputs (kept secret for anti-cheat purposes).
- Third-party model checkpoints or dataset snapshots committed into the repo.

## Pull request process

1. Fork the repo and create a feature branch off `main`.
2. Make your change; keep commits focused and descriptive.
3. Make sure existing self-checks pass.
4. Open a PR. A maintainer will review within about a week.

## Code style

Follow the existing code style in the repo and run the project's formatter / linter before submitting.

## Repository layout

```text
cases/              case definitions and public cards
assets/             local resource links created by preparation scripts
kacobench/          shared interfaces, agent integration, scoring, and timing
  operations/       agent-run drivers: run context, workspace builder, agent configuration
  data_assets/      dataset download and processing logic, pinned download recipes
  inputs/l1/        L1 synthetic input generation
  inputs/l2/        L2 formal input panels and prepared-package I/O
  inputs/l3/        L3 dataset records and public self-check samples
  evaluation/l1/    public L1 reference execution
  evaluation/l2/    L2 reference execution, including INT8 quality baselines
  evaluation/l3/    L3 model execution and task metrics
  evaluation/grading/ formal L1/L2/L3 graders, one-case and suite entry points,
                    and contained grading (grading/containment/)
  sandbox/          candidate-side process isolation and communication
scripts/            setup, resource preparation, and experiment entry points
docs/               user guides and benchmark contracts
```

`kacobench/inputs/` contains Python code; `assets/` links to locally prepared resources.
`evaluation/l1`, `l2`, and `l3` provide reference execution and task metrics;
`evaluation/grading/` combines reference and candidate execution, quality checks,
timing, and scores. `sandbox/` handles process isolation and communication.

A solver workspace receives a copy of `kacobench/` without the maintainer-only directories
`cli/`, `operations/`, `data_assets/`, `inputs/l1/`, `evaluation/grading/` and
`evaluation/l2/int8_baselines/` (`kacobench/workspace_policy.py:MAINTAINER_ONLY_DIRS`).

## Contributor License Agreement (CLA)

Before we can accept your contribution, you need to sign the ByteDance Contributor License Agreement (CLA). A bot will comment on your PR and guide you through a one-time signing process.

## Code of Conduct

Please keep discussions respectful and constructive, following standard open-source community norms.
