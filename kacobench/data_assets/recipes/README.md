# Dataset download definitions

These recipes record public dataset locations, pinned revisions and source files.
Run `scripts/prepare_assets.sh <asset-root>` from the repository root; the existing
builders read the recipes and prepare `datasets/source` and `datasets/eval`.

| Data | Recipe |
| --- | --- |
| ARC-Challenge | [arc_challenge.json](arc_challenge.json) |
| GSM8K | [gsm8k.json](gsm8k.json) |
| HellaSwag | [hellaswag.json](hellaswag.json) |
| SST2 | [sst2.json](sst2.json) |
| ADE20K | [ade20k.json](ade20k.json) |
| CIFAR100 | [cifar100.json](cifar100.json) |
| HotpotQA | [hotpotqa.json](hotpotqa.json) |
| HumanEval | [humaneval.json](humaneval.json) |
| IFEval | [ifeval.json](ifeval.json) |
| NTREX | [ntrex.json](ntrex.json) |
| CNN/DailyMail | [cnndm.json](cnndm.json) |
| FLEURS | [fleurs.json](fleurs.json) |
| LibriSpeech | [librispeech.json](librispeech.json) |
| MMAU | [mmau.json](mmau.json) |
| MSR-VTT | [msrvtt.json](msrvtt.json) |
| OCRBench | [ocrbench.json](ocrbench.json) |
| olmOCR-bench | [olmocr.json](olmocr.json) |
| ProteinGym | [proteingym.json](proteingym.json) |
| Swiss-Prot | [swissprot.json](swissprot.json) |
| PCam | [pcam.json](pcam.json) |
| Genomic Benchmarks | [genomic_benchmarks.json](genomic_benchmarks.json) |
| LAMBADA | [lambada.json](lambada.json) |
| FLORES | [flores.json](flores.json) |
| COCO | [coco2017.json](coco2017.json) |
| Prithvi-WxC weather data | [prithvi_wxc.json](prithvi_wxc.json) |
| Synthetic OCR fonts | [dejavu_fonts.json](dejavu_fonts.json) |
| BGE / TREC-COVID | [beir_trec_covid_anserini_bm25_top100.json](beir_trec_covid_anserini_bm25_top100.json) |
| Graphormer / PCQM4Mv2 | [ogb_pcqm4mv2_valid_4096.json](ogb_pcqm4mv2_valid_4096.json) |

Builders retain the existing selection and conversion rules. Prithvi computes its
required weather filenames from the selected timestamps. Octo uses the Bridge debug
data in its pinned source checkout; MatterGen generates inputs from its model.
Their model and code dependencies remain in the source and checkpoint preparation steps.

For the four generic text datasets, case metadata also retains the repository,
revision and split used to identify runtime cache files. Those bindings must agree
with the download recipe when changing a dataset version. The recipes are read by
preparation code, not by grading or solver workspaces.
