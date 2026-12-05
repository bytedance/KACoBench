# KACoBench

[English](README.md) | 中文README

KACoBench 评估编码 Agent 在神经网络推理上进行 **K**ernel–**A**lgorithm **Co**-optimization
（Kernel 与算法协同优化）的能力。算法决定计算什么（例如量化、稀疏、低秩近似或重新组织的递推计算），
Kernel 决定计算跑得多快，Agent 可以同时改动两者。解法相对固定参考实现的加速比计入得分，
但前提是满足该 case 的质量约束。

Case 的输入保留了真实模型的数值和结构特性，例如离群通道、因果掩码、共享权重和递推状态，
Agent 可以利用这些特性来设计算法和 Kernel。

![KACoBench 概览：(a) 算法设计决定计算内容，Kernel 实现决定实际加速；(b) 三个层级的 case 提供真实或生成的输入以及质量约束](docs/figures/kaco_overview.png)

<sub>\* L3 中 Octo 和 MatterGen 两个 case 用输出误差代替任务性能。</sub>

## 基准概览

KACoBench 共有 **203 个 case**，分为三个层级：

| 层级 | 优化对象 | 输入 | Family | Problem | Case |
| --- | --- | --- | ---: | ---: | ---: |
| **L1 — 局部算子** | 基础计算：矩阵乘、索引计算、卷积、递推 | 按来源模型的形状和数值特性生成 | 4 | 10 | 67 |
| **L2 — 模块** | 从 L3 模型中抽取的模块，例如注意力、前馈网络、专家路由和状态更新 | 真实前向过程中捕获的权重和激活 | 7 | 63 | 92 |
| **L3 — 模型** | 30 个模型在真实任务上运行，覆盖文本、视觉、音频、视频、多模态、生物、化学、病理、气象和机器人；文本模型分别有 prefill、decode 和完整生成的 case | 真实 checkpoint 和任务数据 | 10 | 44 | 44 |

每个 case 都有公开的 `card.md`，说明任务、接口和质量约束。可浏览 [case 目录](cases)、
[case 结构](docs/agent_interface.md#case-structure)和 [L3 模型与数据集](docs/model_dataset_downloads.md)。

## 一个 case 如何评测

1. **工作区。** 框架为 Agent 准备工作区，包含 case 说明、提交接口、质量约束和公开输入。
   在正式模式下，私有评测输入和答案对 Agent 不可见。
2. **优化。** Agent 编写 `solution.py`，用 **self-check** 测试，self-check 在公开输入上报告正确性、质量和速度。
3. **正式评测。** 运行结束后，框架选取通过 self-check 的最快版本，在私有输入上评测。
4. **审查（可选）。** 另一个审查 Agent 阅读被评测的源代码，检查是否作弊（例如回放答案、只在计时时跳过计算），
   发现确凿证据时将该 case 标记为作弊。

## 计分

- **质量。**
  - L3：候选的任务指标最多比参考差 1%，比参考更好不扣分。Octo 和 MatterGen 改为限制输出误差不超过 1%。
  - L1/L2：相对参考输出的相对 L2 误差，不得超过同一输入上参考 INT8 实现的误差，
    且该上限不超过 0.117（L1）和 0.287（L2）。
- **速度。** 构造（`__init__`）不计时；`forward()` 在与参考实现相同的 GPU 上计时：预热 5 次后测 30 次，取中位数。
- **Case 得分。** 相对参考的加速比，在该 case 的各个评测输入上取几何平均，最低按 1 计。
  未通过质量或执行检查、或被确认作弊的 case 记为 1。
- **总分。** 依次在 case、problem、family、层级之间取等权几何平均，得到总分。

具体规则见[评分说明](docs/scoring_rationale.md)。

## 快速开始

需要：带 NVIDIA GPU 的 Linux 主机；Python 3.11，且系统 Python 可用 CUDA 版 PyTorch 和 Triton
（测试版本为 PyTorch 2.9.1、CUDA 12.9、Triton 3.5.1）；[`uv`](https://docs.astral.sh/uv/)；
约 210 GB 磁盘用于模型权重、数据集和 L2 输入；以及一个 Agent CLI（Claude Code、Codex CLI 或 Gemini CLI）。
完整要求见[使用教程](docs/tutorial.md)。

```bash
make setup                                           # Python 环境
./scripts/prepare_assets.sh /path/to/kaco-assets     # 权重和数据集（L1 不需要）
./scripts/prepare_l2_inputs.sh /path/to/kaco-assets  # L2 输入（仅 L2 需要）
bash kaco-containment-setup.sh                       # 正式模式；需要免密 sudo

cp -n config.example.yaml config.yaml   # 填写 agent.base_url、agent.model 和 agent.cmd
cp -n .env.example .env                 # API token 写在这里，不要写进 config.yaml

uv run --locked kaco agent run \
  --config config.yaml \
  --case cases/l1/matrix_multiplication/dense_gemm/q_projection__batch1_decode \
  --device cuda \
  --out /path/outside/repo/q-projection-run
```

运行结果在输出目录的 `report.json` 中。默认运行限制与论文一致：每个 case 2 小时、100 轮 Agent 交互。

**正式模式**是产出基准结果的必要条件：Agent 以独立用户运行，读不到答案；每个提交都以低权限用户评测。
没有 root 权限时，可以用[开发模式](docs/tutorial.md#development-mode)调试，但其结果不是正式结果。
请在专用、可信的机器上运行 KACoBench：框架不隔离网络（见[网络信任边界](docs/tutorial.md#network-trust-boundary)）。

本仓库不包含模型权重和数据集。准备脚本会从上游来源下载它们，使用条款见[模型与数据指南](docs/model_dataset_downloads.md)。

## 文档导航

| 目标 | 从这里开始 |
| --- | --- |
| 按步骤运行实验 | [使用教程](docs/tutorial.md) |
| 复现论文设置 | [教程：复现论文](docs/tutorial.md#10-reproduce-the-paper-settings) |
| 准备模型、数据集和 L2 输入 | [资源准备](docs/prepare_assets.md)、[L2 输入](docs/l2_materialization_cli.md) |
| 查找数据来源和选择规则 | [模型/数据来源](docs/model_dataset_downloads.md)、[选择规则](docs/dataset_selection.md) |
| 编写解法 | [提交接口](docs/agent_interface.md) |
| 理解评分 | [评分说明](docs/scoring_rationale.md) |
| 参与贡献 | [贡献指南](CONTRIBUTING.md)（含仓库结构）、[脚本结构](scripts/README.md) |

## 引用

如果你的研究使用了 KACoBench，请引用我们的[论文](https://arxiv.org/abs/2612.05286v1)：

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

## 贡献

欢迎贡献代码和文档。贡献流程及贡献者许可协议（CLA）要求见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 行为准则

参与本项目及社区时，请阅读并遵守[字节跳动贡献者行为准则](CODE_OF_CONDUCT.md)。

## 安全

如发现潜在安全问题，请通过[安全中心](https://security.bytedance.com/src)
或邮件 [src@bytedance.com](mailto:src@bytedance.com) 联系字节跳动安全团队。
**请勿通过公开 GitHub Issue 报告安全问题。** 完整披露政策见 [SECURITY.md](SECURITY.md)。

## 许可证

Copyright (c) 2026 ByteDance Ltd. and/or its affiliates.

本项目采用 [Apache-2.0 许可证](LICENSE)。引入或改编的第三方代码仍遵循
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 中列出的各自许可证。

项目许可证不替代外部模型或数据集的许可证。部分资源限制商业用途或需要另行获得许可，
具体条款请查阅[模型与数据指南](docs/model_dataset_downloads.md)。
