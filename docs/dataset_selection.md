# Dataset selection and reproduction

KACoBench distributes preparation code and source/selection records, not third-party
datasets or processed benchmark samples. Users download the pinned public sources
and run the builders through `scripts/prepare_assets.sh`. See
[asset preparation](prepare_assets.md) for the command and environment requirements.

The active case metadata and builders below define the source and selection
parameters. Runtime public-panel selection is documented in [L3 self-check panels](#l3-self-check-panels).

## Reproduction rules

- Use the declared repository revision or release, configuration and split. Do not
  substitute a newer revision, another split, or an old subset with a similar name.
- Preserve source order: "first" means the stored order in the pinned source or
  processed proxy. Filesystem enumeration order and model results are not selectors.
- Use the seed, sample identifiers, hash ranking and tie-breaking implemented in
  the linked builder. Hashes used to select examples are part of the recipe even
  when downloaded files are not subjected to historical whole-file hash checks.
- Keep formal and public inputs/references separate. A processed source asset can
  contain more rows than a final scoring or public self-check panel.
- Retain generated manifests with the local assets. They record source versions,
  selection parameters, row counts and output filenames. They are provenance, not
  prerequisites for reusing an otherwise complete existing resource directory.
- Run builders in a separate output directory when filling a partial installation.
  Copy only missing outputs into the resource root. Preserve differing existing
  files for comparison; do not overwrite them with a newly selected subset.

## Text and synthetic assets

| Asset | Pinned source / split | Selection and output | Implementation / source record |
| --- | --- | --- | --- |
| GSM8K train cache | `openai/gsm8k`, `main`, revision `740312add88f781978c0658806c59bc2815b9866`, train | Preparation retains the first 128 training rows in source order. Preserve question text and extract the final numeric answer using the existing converter. | [converter](../kacobench/inputs/l3/datasets.py) |
| HellaSwag public quality | `Rowan/hellaswag`, revision `218ec52e09a7e7462a5400043bb9a69a41d06b76`, train | First 128 training rows and all four choices, using the existing text normalization. No random sampling. | [converter](../kacobench/inputs/l3/datasets.py), [public selection](../kacobench/inputs/l3/public_panel.py) |
| SST-2 public quality | `nyu-mll/glue`, `sst2`, revision `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c`, train | Prepare the full training text cache; public quality selects the first 64 examples of each class, preserving source order. A 128-row prefix alone need not contain 64 of each class. Validation/scoring data is unchanged. | [cache driver](../scripts/assets/build_dataset_cache.py), [public selection](../kacobench/inputs/l3/public_panel.py) |
| IFEval formal | `google-research/google-research`, revision `1eb8bb0cbe5fd9072311ae3fd760e3644fee690b`, official 541-row JSONL | First 60 rows in physical source order; sample ID derives from the official key. The same prefix of an existing 541-row processed asset is equivalent. | [builder](../scripts/data_assets/build_ifeval.py) |
| IFEval public self-check | Same pinned checker implementation; synthetic requests | The 25 requests, checker IDs and parameters are explicitly defined in `CASES`. Use the stored order and seed `20260820` for sample IDs. Do not sample official scoring prompts. The builder writes `inputs.jsonl` and `references.jsonl` directly under the dataset root. | [definitions](../kacobench/data_assets/ifeval_fixture.py), [builder](../scripts/data_assets/build_ifeval_self_check_fixture.py) |
| Document OCR public self-check | Synthetic documents; DejaVu Fonts 2.37 | Render the eight fixed templates in stored order: paragraph, two-column, table, formula, header/footer, key/value, numbered list and mixed layout. Text, geometry and expected facts are defined in code; no model generates them. | [templates](../kacobench/data_assets/document_self_check_fixture.py), [builder](../scripts/data_assets/build_document_self_check_fixture.py) |
| Graphormer public self-check | PCQM4Mv2 `RELEASE_v1`, official train split | First 128 indices in `split_dict.pt['train']`, looked up in `raw/data.csv.gz` and written in that split order. It is not the first 128 CSV rows or a sample of the valid panel. | [builder](../scripts/data_assets/build_pcqm4mv2_proxy.py) |
| olmOCR formal panel | `allenai/olmOCR-bench`, revision `54a96a6fb6a2bd3b297e59869491db4d3625b711` | From the aligned 1,403-row input/reference lists, take positions 1, 6 and 12 within each of seven categories, then retain their global source order: 21 PDFs. | [panel builder](../scripts/data_assets/build_l3_panels.py) |

## Audio and video proxies

These builders produce reusable training proxies. The smaller counts consumed by
public self-check (for example, 16 Whisper or 8 Seamless examples) are selected
afterward according to [L3 self-check panels](#l3-self-check-panels).

| Asset | Pinned source / split | Selection rule | Implementation / source record |
| --- | --- | --- | --- |
| LibriSpeech train proxy | `openslr/librispeech_asr`, revision `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1`, `clean/train.100/0000.parquet` only | 128 utterances stratified by decoded-duration quartile, with seed `20260820`. Within strata, rank by SHA-256 of seed, `proxy`, utterance ID and FLAC digest; retain the output order implemented by the builder. Write inputs, references, audio sidecar and selected FLAC blobs. | [selection](../kacobench/data_assets/librispeech_clean.py), [builder](../scripts/data_assets/build_librispeech_clean.py) |
| FLEURS train fixture | `google/fleurs`, revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, German train audio and English train references | Align by sentence ID. Select one German utterance per aligned sentence by the `utterance` hash rank. Split the duration-sorted population into quartiles; select 16 rows for each sex/quartile stratum, 128 total. Seed `20260820`; `fixture` ranks within strata and `fixture-output` determines output order. | [selection](../kacobench/data_assets/fleurs_de_en.py), [builder](../scripts/data_assets/build_fleurs_de_en.py) |
| MSR-VTT train proxy | `friedrichor/MSR-VTT`, revision `c1af215a96934854f42683c19c51391aaee6f962`, official train-7k annotations | Allocate 128 slots proportionally across categories, floor quotas then distribute the remainder by fractional quota and category ID. Rank each category by SHA-256 of `20260820:video_id`; order selected rows by SHA-256 of `20260820:proxy-order:video_id`. Keep all 20 training captions per video. | [selection](../kacobench/data_assets/msrvtt.py), [builder](../scripts/data_assets/build_msrvtt.py) |
| MMAU / Voxtral | `gamma-lab-umd/MMAU-test-mini`, revision `ccd9696c0111ea7060827598f310558df0b71b0a`, release `v05.15.25` | Prepare all 1,000 rows in pinned Parquet order, cross-checking official metadata by sample ID. The formal panel takes the first 90 rows per task (speech, sound, music), 270 total. Public self-check excludes those rows and takes the first 8 remaining rows per task, 24 total. Referenced audio bytes come from the same Parquet rows; multiple questions can share an audio file. | [builder](../scripts/data_assets/build_mmau.py), [formal selection](../scripts/data_assets/build_l3_panels.py), [public selection](../kacobench/inputs/l3/public_panel.py) |

The full original archives can stay on the download machine. Run the same builders
there into an empty directory, then transfer the outputs into the matching `<asset-root>/datasets/source/` or
`<asset-root>/datasets/eval/` location described in [asset preparation](prepare_assets.md),
including referenced media and generated manifests.
For an existing partial installation, only missing proxy files/media need copying;
keep the existing formal data. No absolute download-machine paths are needed by the
processed media references. Follow any separate source/runtime requirements in
[asset preparation](prepare_assets.md).

## COCO training subsets

All three use official COCO 2017 training annotations. They do not use validation
images as substitutes for training images.

- **Detection proxy v2:** visit the 80 official category IDs in increasing order.
  For each category, choose the lowest image ID not already selected. Download
  only those 80 image filenames and retain their annotations and attribution.
  [Selector](../kacobench/data_assets/coco2017_proxy.py),
  [builder](../scripts/data_assets/build_coco2017_assets.py).
- **Caption proxy:** reuse those exact 80 images, ordered by the seeded hash of
  `coco:train2017:image:<id>`, with all training captions for each image.
- **Text-to-image proxy:** rank training captions by
  `SHA256('20260820:coco:train2017:caption:<id>')`, tie-break by caption ID, and take
  128. Each generation seed is the big-endian integer from the first eight
  bytes of `SHA256('20260820:coco:train2017:caption:<id>:generation')`.
  This proxy requires captions and seeds, not training images.

Caption and text-to-image outputs are implemented together in
[build_coco_caption_panels.py](../scripts/data_assets/build_coco_caption_panels.py).

## Octo reference actions

Observation selection remains defined by
[build_octo_inputs.py](../scripts/data_assets/build_octo_inputs.py):
Octo v0.1.0 source `37951e4e6d708fd76374f6e09e716763fe2673b1`, its Bridge debug
fixture, and checkpoint `rail-berkeley/octo-base@39d6c88fdbbcf6f841481a7d732f68c612d04609`.

Use the debug fixture's canonical train split (25 episodes, four instruction
classes). Rank episodes within each class using the builder's domain-separated
`episode` hash; reserve the first episode of every class and a second episode from
the largest class for public self-check. This leaves 20 formal and five public
episodes with no overlap. Within each class, rank transformed windows using the
`window` hash of panel name, class, episode identity and timestep; take 16 formal
or four public windows, yielding 64 and 16 observations. The generated
`selection.json` records their episode identities and timesteps.

The public action-reference recipe is `octo_reference_v3`, seed root `1111`.
For each panel size (64 formal / 16 public), initialize NumPy's generator with
`SeedSequence([1111, panel_size])`; select four distinct int32-range seeds per
example without replacement. See
[reference_seeds](../kacobench/evaluation/l3/octo_action_fidelity.py) and
[reference generator](../scripts/data_assets/build_octo_references.py).
Generation writes `references.json` with the seed recipe and source/model revisions.
Use the documented CUDA JAX environment. Historical references without this binding
are not substitutes, even when observations match. Numerical outputs still require
validation on the target runtime; a fixed seed alone does not promise identical
floating-point output across different hardware/software stacks.

## Other datasets

Other source panels (PCam, ProteinGym,
Swiss-Prot, BGE, CIFAR-100 and others) use the builders under
[`scripts/data_assets/`](../scripts/data_assets/). Generated manifests stay with
the local resources. Current formal subset
bindings are in `cases/l3/**/meta.json`; subsequent public splits and exclusions
are described in [L3 self-check panels](#l3-self-check-panels).

## L3 self-check panels

The preparation rules above produce source/proxy assets. Each self-check consumes
only the smaller panel listed below; its row count can differ from the stored
asset. Additional case-specific fixtures are listed in the
[model/data guide](model_dataset_downloads.md#3-additional-self-check-sources-and-auxiliary-models).

Baseline and candidate are evaluated on the same public panel using the task
metric outside timing repeats. Self-check reports both metrics, their relative
error and the quality verdict using the configured L3 limit (1% by default).
Passing this small panel does not guarantee a passing formal grade.

| Task | Public quality panel per self-check |
| --- | --- |
| Whisper | First 16 entries of the LibriSpeech train-clean-100 proxy |
| Seamless | First 8 entries of the aligned FLEURS de→en train proxy |
| Voxtral | MMAU test-mini outside the formal panel; first 8 each of speech, sound, music |
| Mamba HellaSwag | First 128 train questions, all four choices |
| Qwen CNN/DailyMail (all three phases) | First 16 entries of the train proxy |
| EXAONE HumanEval (all three phases) | Existing 8 tasks at zero-based source indices 35–42; excluded from the 156-task grader panel |
| Granite SST-2 | First 64 train examples per class |
| Stable Diffusion | First 8 entries of the COCO train2017 caption proxy |
| ProtGPT2 | Existing 32 Swiss-Prot sequences disjoint from scoring accessions |
| DNABERT / EXAONE-Path PCAM | 256 train bank samples plus 256 disjoint train queries, each balanced by class; k=20 |
| DINOv2 | 500 train bank images (first 5 per class) plus 100 disjoint train queries (next 1 per class); k=20 |
| ESM1v | 64 mutations from each of the 12 formal-source assays, 768 total |
| OPT / LAMBADA (all three phases) | First 128 examples of the frozen test source; excluded from formal scoring |
| Graphormer | First 128 labeled molecules in the official PCQM4Mv2 train split order |
| Kosmos2 | First 32 COCO train2017 caption proxy images, with all reference captions |
| BGE | First 5 complete TREC-COVID query groups in frozen order; 100 candidates per query |
| Qwen3.5-0.8B IFEval (all three phases) | All 25 synthetic checker-coverage requests (the IFEval public self-check above); no official prompts |
| Granite HotpotQA (all three phases) | First 8 entries of the HotpotQA distractor train proxy |
| Mistral GSM8K (all three phases) | First 4 entries of the GSM8K train cache |
| ERNIE NTREX (all three phases) | All 64 rows of the hash-selected FLORES-200 dev eng_Latn→zho_Hans fixture |
| GPT-Neo ARC-Challenge | First 16 ARC-Challenge train questions |
| LongVILA MSR-VTT | First 3 entries of the MSR-VTT train-7k proxy, with all 20 captions each |
| DeepSeek-OCR olmOCR | First 3 of the 8 synthetic document templates, rasterized at 144 dpi |
| DeepSeek-VL OCRBench | First 3 of the 6 variant-0 synthetic OCR images (one per family) |
| YOLOX | All 80 images of the COCO train2017 detection proxy v2 |
| InternImage ADE20K | First 16 entries of the ADE20K train proxy |
| Octo | 16 public observations from the reserved Bridge debug episodes, compared with reference actions |
| Prithvi-WxC | One public MERRA-2 initialization (2020-01-01T12:00Z) outside the formal panel |
| MatterGen | One denoiser input from sampler iteration 300 of an independent run (seed 20260822), compared with the baseline outputs |

"First" refers to persisted source/proxy order, not model results. KNN bank
samples are selected first, then queries from the remaining samples.

### Self-check scoring details

- **ESM1v:** select variants with
  `random.Random("kaco-proteingym-public-v1:" + assay_id).sample(sorted(variant_ids), 64)`
  and preserve source row order. Formal grading excludes those 768 mutations,
  leaving 39,432. Both paths report native macro-mean Spearman and compute relative
  error on that metric.
- **HumanEval:** public tasks occupy source indices 35–42; the other 156 tasks are
  used for formal grading in source order. Both paths use the pinned EXAONE
  non-thinking chat template and request a complete Python program. The scorer
  removes a Markdown code fence, if present, and executes the program with the
  official imports, helper functions and tests. Quality generation uses greedy
  decoding, PyTorch math SDPA and `panel_batch_size=1` for baseline and candidate.
- **DINOv2:** handoff copies the selected 600 CIFAR-100 train images and labels.
  Baseline and candidate each embed them once outside timing repeats. Formal
  grading uses a 7,500-image train bank and 1,000 test queries.
- **OPT:** all three phases use normalized last-word exact match. Formal grading
  excludes the 128 public examples and uses the remaining 5,025 examples.
- **BGE:** both splits use graded nDCG@10. Formal grading excludes the five public
  queries and uses the remaining 45 queries (4,500 pairs).
- **Graphormer:** public and formal paths share graph preprocessing and MAE.
  The formal validation panel contains 4,096 molecules.
- **Kosmos2:** public and formal paths use the official processor and CIDEr.
  The formal panel contains 800 images.
