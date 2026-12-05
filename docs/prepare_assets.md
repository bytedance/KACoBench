# Prepare all model and dataset assets

Use the GPU environment described in the [installation guide](tutorial.md#1-install-the-runtime).
Run from the repository root:

```bash
make setup
./scripts/prepare_assets.sh /path/to/kaco-assets
./scripts/prepare_l2_inputs.sh /path/to/kaco-assets
```

Model downloads run with up to **3 concurrent tasks** by default. Use
`--download-jobs 5` for up to five, or `--download-jobs 1` for sequential downloads:

```bash
./scripts/prepare_assets.sh /path/to/kaco-assets --download-jobs 5
```

The limit applies to model tasks; other preparation stages and read-only checks
remain sequential. Stop the current preparation command before restarting it
with a different limit.

During model downloads, the terminal shows each active model's current file,
bytes received/total, percentage, estimated speed and ETA. Progress is per file;
resumed bytes count toward progress but not speed. Redirected output uses periodic
plain-text updates. Completed and failed tasks remain in the stage log.

## Resource layout

Use the same resource root for both preparation commands. The standard layout is:

- `checkpoints/`: model weights and auxiliary tokenizers;
- `sources/`: pinned third-party model source trees;
- `datasets/source/`: downloads and base datasets used for selection;
- `datasets/eval/`: selected inputs, references and media for grading and self-check;
- `materialized_l2/` and `materialized_l2_self_check/`: captured L2 inputs.

The scripts create runtime links under `assets/`; the datasets link
points to `datasets/eval/`. Links already pointing elsewhere are reported as
conflicts and are not replaced. Existing resources are not moved or overwritten.

Users download the resources themselves; the repository does not distribute
weights, datasets or processed samples. See the [model/data guide](model_dataset_downloads.md)
for sources and terms, [data recipes](../kacobench/data_assets/recipes/README.md)
for download definitions, and [dataset selection](dataset_selection.md) for
splits, ordering, seeds and generation rules.

Dataset builders can also run on a download machine. Transfer the finished
`datasets/eval/` for L3 evaluation. For L2 preparation, also transfer
`datasets/source/coco_caption_panels/t2i_{inputs,references}.jsonl` for Stable Diffusion,
along with the required model weights and sources.

`prepare_assets.sh` covers the 30 models and 44 L3 cases: it prepares pinned source
trees, weights and tokenizers, builds InternImage's extension, processes datasets,
and selects scoring panels. Model captures and references require GPU execution.
`prepare_l2_inputs.sh` then captures [L2 inputs](l2_materialization_cli.md).

## Requirements

- Java 11+ for the original Pyserini 0.12.0 BM25 recipe. Install Java using the machine's
  package manager and confirm `java -version` succeeds.
- Network access to the public upstream repositories and dataset hosts. Configure any required
  Hugging Face access token in the environment before running.
- Behind an HTTP(S) proxy (`https_proxy`), also set `NLTK_ALLOW_PROXIED_URLOPEN=1`: NLTK 3.10
  refuses proxied downloads otherwise, and the IFEval data needs its `punkt_tab` tokenizer.
- Some hosts can be very slow from some regions. The UniProt archive (1.7 GB) is fetched from EBI,
  with uniprot.org as fallback; the Graphormer checkpoint falls back to Zenodo when its official
  URL fails.
- Sufficient disk space: about 210 GB for the asset root (weights
  about 165 GB, datasets about 20 GB, L2 inputs about 24 GB), plus about 10 GB for the Python
  environments and temporary download caches.

The asset script does not install or upgrade Python packages.

## Preview, retry and logs

After fixing an error, rerun the same command with the same resource root to reuse
completed work. Do not run two preparation commands against the same directory.

```bash
# Print the four commands; no downloads, links or output files are created.
./scripts/prepare_assets.sh /path/to/kaco-assets --plan

# Repeat the complete command after fixing a failed download or missing dependency.
./scripts/prepare_assets.sh /path/to/kaco-assets

# Retry one stage only. This does not claim that all resources are ready.
./scripts/prepare_assets.sh /path/to/kaco-assets --only data

# Read-only offline check; no downloads, captures, links, directories or logs are written.
./scripts/prepare_assets.sh /path/to/kaco-assets --verify-only
```

Stages are `sources`, `weights`, `data`, and `panels`. Logs and the latest result
are stored in `<asset-root>/.kaco/prepare_assets/`. A failed stage makes the run
exit nonzero; other stages are still attempted. A full run must finish with
`READY` and exit code 0; a selected-stage retry checks only that stage.

For an existing resource root, start with `--verify-only`. `USE` means existing files are reused;
`LINK NEEDED` identifies a downloaded HF snapshot that still needs its standard runtime symlink
during normal preparation. `DOWNLOAD` and `BUILD` appear only during normal preparation for missing resources.
A broken link, invalid existing file, or incomplete processed dataset is reported as a conflict;
the command does not automatically overwrite or rebuild that existing data. Builders that
would also replace an existing neighboring dataset are likewise blocked.

Models use pinned revisions and source commits; datasets use pinned releases.
HF snapshots require model configuration, weight files and all referenced shards.
Missing snapshot files are downloaded individually. Dataset reuse checks the
required files; original download archives are not needed to reuse complete
processed data. Execution dependencies are checked separately.

Downloads require a successful complete response and publish only completed files.
Normal loading does not compare historical whole-file SHA/MD5 values. Hashes used
for deterministic sample selection remain part of the selection recipe. A retry
reuses completed resources but does not guarantee resuming every interrupted file.

Use `CUDA_VISIBLE_DEVICES` to select the GPU for both MatterGen and Octo, for example:

```bash
CUDA_VISIBLE_DEVICES=0 ./scripts/prepare_assets.sh /path/to/kaco-assets
```

`--device cuda:N` selects the MatterGen device within the visible set. The default is `cuda:0`.
If using a prepared interpreter outside `.venv`, set `KACO_PREPARE_PYTHON` to its executable;
`KACO_OCTO_PYTHON` and `KACO_BM25_PYTHON` may similarly select the separate compatibility environments.

## Model-generated references

Octo reference generation requires the GPU/JAX runtime prepared by setup. See
[Octo selection and reference rules](dataset_selection.md#octo-reference-actions).

MatterGen generates inputs and references from the same sampler capture, with
fixed seeds and deterministic operations enabled. Different hardware and numerical
stacks can still produce floating-point differences.
