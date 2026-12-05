# KACoBench

English | [中文README](README.zh_CN.md)

KACoBench evaluates coding agents on **K**ernel–**A**lgorithm **Co**-optimization for neural
network inference. The algorithm decides what to compute (for example quantization, sparsity,
low-rank approximation or a reformulated recurrence); the kernel decides how fast it runs. An agent
may change both. Its solution earns credit for its speedup over a fixed reference implementation,
but only if it meets the case's quality constraint.

Case inputs keep the numerical and structural properties of real models, such as outlier
channels, causal masks, shared weights and recurrent state, so agents can exploit them when
designing algorithms and kernels.

![KACoBench overview: (a) algorithm design determines the computation and kernel implementation determines the speedup; (b) cases at three levels provide real or generated inputs and a quality constraint](docs/figures/kaco_overview.png)

<sub>\* Octo and MatterGen, two L3 cases, use output error instead of task performance.</sub>

## Benchmark at a glance

KACoBench has **203 cases** at three levels:

| Level | What is optimized | Inputs | Families | Problems | Cases |
| --- | --- | --- | ---: | ---: | ---: |
| **L1 — local operations** | Basic computations: matrix multiplication, indexed computation, convolution, recurrences | Generated, with shapes and value properties taken from the source models | 4 | 10 | 67 |
| **L2 — modules** | Modules extracted from the L3 models, such as attention, feed-forward, expert routing and state updates | Weights and activations captured from real forward passes | 7 | 63 | 92 |
| **L3 — models** | 30 models on real tasks across text, vision, audio, video, multimodal, biology, chemistry, pathology, weather and robotics; text models have separate prefill, decode and full-generation cases | Real checkpoints and task data | 10 | 44 | 44 |

Each case has a public `card.md` describing its task, interface and quality constraint. Browse the
[case tree](cases), the [case structure](docs/agent_interface.md#case-structure) and the
[L3 models and datasets](docs/model_dataset_downloads.md).

## How a case is evaluated

1. **Workspace.** The harness gives the agent a workspace with the case card, the submission
   interface, the quality constraint and public inputs. In official mode, private evaluation inputs
   and answers stay out of the agent's reach.
2. **Optimization.** The agent writes `solution.py` and tests it with **self-check**, which reports
   correctness, quality and speed on the public inputs.
3. **Final evaluation.** When the run ends, the harness takes the fastest version that passed
   self-check and evaluates it on private inputs.
4. **Review (optional).** A separate review agent reads the graded source for cheating, such as
   replaying answers or skipping work while timed, and marks the case as cheating if it finds
   concrete evidence.

## Scoring

- **Quality.**
  - L3: the candidate's task metric may be at most 1% worse than the reference's; better results
    are never penalized. Octo and MatterGen instead limit the output error to 1%.
  - L1/L2: the relative L2 error against the reference output may not exceed the error of a
    reference INT8 implementation on the same input, capped at 0.117 (L1) and 0.287 (L2).
- **Speed.** Construction (`__init__`) is untimed. `forward()` is timed on the same GPU as the
  reference: the median of 30 calls after 5 warm-up calls.
- **Case score.** The speedup over the reference, combined across the case's evaluation inputs by
  geometric mean and floored at 1. A case that fails a quality or execution check, or is confirmed
  as cheating, scores 1.
- **Benchmark score.** Equal-weight geometric means from cases to problems, families, levels and
  the overall score.

See [scoring](docs/scoring_rationale.md) for the exact rules.

## Quick start

You need a Linux host with an NVIDIA GPU, Python 3.11 with a CUDA build of PyTorch and Triton
(tested with PyTorch 2.9.1, CUDA 12.9 and Triton 3.5.1), [`uv`](https://docs.astral.sh/uv/), about
210 GB of disk for model weights, datasets and L2 inputs, and an agent CLI (Claude Code, Codex CLI or Gemini
CLI). The [tutorial](docs/tutorial.md) lists the full requirements.

```bash
make setup                                           # Python environments
./scripts/prepare_assets.sh /path/to/kaco-assets     # weights and datasets (not needed for L1)
./scripts/prepare_l2_inputs.sh /path/to/kaco-assets  # L2 inputs (L2 only)
bash kaco-containment-setup.sh                       # official mode; needs passwordless sudo

cp -n config.example.yaml config.yaml   # set agent.base_url, agent.model and agent.cmd
cp -n .env.example .env                 # put the API token here, never in config.yaml

uv run --locked kaco agent run \
  --config config.yaml \
  --case cases/l1/matrix_multiplication/dense_gemm/q_projection__batch1_decode \
  --device cuda \
  --out /path/outside/repo/q-projection-run
```

The run's result is in `report.json` in the output directory. The defaults are the run limits
used in the paper: 2 hours and 100 agent turns per case.

**Official mode** is required for benchmark results: the agent works as a separate user that
cannot read the answers, and every submission is graded as a low-privilege user. Without root
access, use [development mode](docs/tutorial.md#development-mode) for debugging; its results are
not official. Run KACoBench on a dedicated, trusted machine: it does not isolate the network (see
the [network trust boundary](docs/tutorial.md#network-trust-boundary)).

This repository does not include model weights or datasets. The preparation scripts download them
from their upstream sources; check their terms in the
[model and dataset guide](docs/model_dataset_downloads.md).

## Documentation

| Goal | Where to start |
| --- | --- |
| Run an experiment step by step | [Tutorial](docs/tutorial.md) |
| Reproduce the paper's settings | [Tutorial: reproduce the paper](docs/tutorial.md#10-reproduce-the-paper-settings) |
| Prepare models, datasets and L2 inputs | [Assets](docs/prepare_assets.md), [L2 inputs](docs/l2_materialization_cli.md) |
| Look up data sources and selection | [Model/data sources](docs/model_dataset_downloads.md), [selection rules](docs/dataset_selection.md) |
| Write a solution | [Submission interface](docs/agent_interface.md) |
| Understand scores | [Scoring](docs/scoring_rationale.md) |
| Contribute | [Contributing](CONTRIBUTING.md) (includes the repository layout), [script layout](scripts/README.md) |

## Citation

If you use KACoBench in your research, please cite our [paper](https://arxiv.org/abs/2612.05286v1):

```bibtex
@misc{zhan2026kacobench,
  title = {{KACoBench}: Kernel-Algorithm Co-Optimization for Neural Network Inference},
  author = {Heshen Zhan and Ziwei Zhu and Jiahao Li and Size Zheng and Jialun Cao and Haorui Guo and Youhan Huang and Yufan Song and Hanshi Sun and Ruoyu Sun},
  year = {2026},
  eprint = {2612.05286},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2612.05286v1}
}
```

## Contribution

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution
process and Contributor License Agreement (CLA) requirements.

## Code of Conduct

Please read and follow the [ByteDance Contributor Code of Conduct](CODE_OF_CONDUCT.md)
when participating in this project and its community.

## Security

Please report potential security issues to the ByteDance security team through the
[security center](https://security.bytedance.com/src) or email
[src@bytedance.com](mailto:src@bytedance.com). **Do not create public GitHub Issues for security
reports.** See [SECURITY.md](SECURITY.md) for the full disclosure policy.

## License

Copyright (c) 2026 ByteDance Ltd. and/or its affiliates.

This project is licensed under the [Apache-2.0 License](LICENSE). Included or adapted
third-party code retains the licenses listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The project license does not replace the licenses of external models or datasets. Some resources
restrict commercial use or require separate permission; consult the
[model and dataset guide](docs/model_dataset_downloads.md) for their terms.
