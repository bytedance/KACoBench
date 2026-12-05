# Scripts

Scripts for preparing resources, building agent workspaces, and running KACoBench.
For installation requirements, agent configuration, and evaluation commands, see the
[project README](../README.md#quick-start).

## Prepare resources

Run these commands from the repository root:

```bash
# Install the benchmark and model environments.
make setup

# Prepare model sources, weights, and datasets.
./scripts/prepare_assets.sh /path/to/kaco-assets

# Prepare L2 weights and activations for grading and public self-checks.
./scripts/prepare_l2_inputs.sh /path/to/kaco-assets
```

Use the same asset root for both preparation commands. The L2 step executes the
source models and requires a GPU; it is needed when running L2 cases.

- [Asset preparation](../docs/prepare_assets.md): downloads, dataset preparation, and retries.
- [L2 input preparation](../docs/l2_materialization_cli.md): input packages, source selection, and retries.

## Directory layout

| Location | Responsibility |
| --- | --- |
| `assets/` | Coordinate resource preparation, download model sources and weights, and manage dataset caches. Includes external-source patches in `patches/` and Poppler setup. |
| `data_assets/` | Prepare individual datasets, evaluation subsets, public self-check data, and reference outputs. Called by the asset-preparation flow. |
| `l2_inputs/` | Extract model weights and activations for L2 grading and self-checks. Contains model-specific scripts, shared capture helpers, and capture-manifest assembly. |
| `workspace/` | Build agent workspaces with problem descriptions, public self-checks, and solution snapshots. |
| `agent/` | Run agents, review each case's submitted solution, and summarize results. |

The preparation commands call the model and dataset scripts as needed. Users can
prepare all resources through the two shell entry points above.

## Run and inspect results

Use the CLI from the repository root:

| Command | Purpose |
| --- | --- |
| `uv run --locked kaco agent run` | Run an agent on one case. |
| `uv run --locked kaco agent batch` | Run multiple cases. |
| `uv run --locked kaco agent report <run-root>` | Summarize a batch run. |
| `uv run --locked kaco grade` / `uv run --locked kaco suite` | Grade existing solutions. |

See the [project README](../README.md#quick-start) for complete run commands,
including the configuration and case arguments. Each CLI command also accepts `--help`.

Inside a prepared agent workspace, use `python self_check.py solution.py` to run
its public self-check. To check whether existing grader L2 packages can be loaded,
run `make verify-inputs` from the repository root; this does not regenerate data.
