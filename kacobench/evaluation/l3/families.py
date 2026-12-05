# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""The single declaration of every L3 task family.

An L3 family is the value ``kacobench.operators.route_task_family`` resolves from
``parameters.model_config.task``. Each family is declared ONCE here as an
:class:`L3Family`; every consumer looks its piece up instead of keeping its own
per-family table or if-ladder:

* ``kacobench.dispatch`` — prototype builder and example loader;
* ``l3_eval`` / ``timing_strategies`` — the evaluation and timing strategies
  (``L3EvalSpec`` / ``L3TaskSpec``);
* ``grading.l3_grader`` / ``grading.l3_isolated`` — isolated timing route and
  label-isolated candidate accuracy;
* ``sandbox.candidate_reducers`` / ``sandbox.candidate_proxy`` — worker output
  reduction kind and the batch-key allow-list.

Callables are referenced as ``"module:attribute"`` strings and resolved on use,
so this module stays standard-library only: the candidate worker and the public
self-check can import it without loading model code, and the declaration has no
import cycle with the modules it names. Adding a family means adding one entry
to ``_FAMILIES`` (plus its ``route_task`` in ``kacobench.operators``).
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping

_L3 = "kacobench.evaluation.l3"
_DISPATCH = "kacobench.dispatch"
_EVAL = f"{_L3}.l3_eval"
_TIMING = f"{_L3}.timing_strategies"
_GRADER = "kacobench.evaluation.grading.l3_grader"
_ISOLATED = "kacobench.evaluation.grading.l3_isolated"


def resolve(ref: str) -> Any:
    """Import and return the object named by a ``"package.module:attribute"`` reference."""
    module_name, sep, attribute = ref.partition(":")
    if not sep or not attribute:
        raise ValueError(f"malformed L3 family reference {ref!r}")
    obj: Any = importlib.import_module(module_name)
    for part in attribute.split("."):
        obj = getattr(obj, part)
    return obj


@dataclass(frozen=True)
class L3Family:
    """Everything that differs between L3 families, declared in one place.

    Callable fields are ``"module:attribute"`` references (see :func:`resolve`).

    name                  route_task_family value.
    default_timing_phase  timing phase reported before the family's timing strategy runs.
    build_case_input      prototype builder ``(meta, root, *, device, allow_download) -> dict``.
    load_helper           tokenizer / processor loader ``(recipe, *, allow_download) -> helper``.
    make_baseline_fn      ``(*, case_input, ref_dtype) -> reference forward``.
    eval_accuracy         in-process task metric ``(forward_fn, by_task, *, helper, ...)``.
    prepare_timing        timing strategy ``(*, scored_by_task, ...) -> (make_call, input_for, phase)``.
    isolated_eval         label-isolated candidate accuracy (``grading.l3_isolated``).
    reducer_kind          worker-side output reduction (``sandbox.candidate_reducers``).
    batch_input_keys      tensor keys the evaluator may ship to the worker (label-isolation guard).
    load_examples         family example loader ``(meta, *, max_examples[, allow_download])``;
                          ``None`` uses the generic ``eval.dataset_recipe`` loader.
    loader_allow_download whether ``load_examples`` accepts ``allow_download``.
    timed_kind            isolated worker timing kind.
    timed_batch_keys      keys selected from the family's timing input and shipped per timed call
                          (a literal tuple or a ``"module:CONSTANT"`` reference); ``None`` = the
                          worker builds the timed input from the seed.
    timed_batch           custom selector ``timing_input -> wire dict`` (overrides the keys).
    timed_route           phase-dependent ``(family, case_phase, params) -> (timed_kind, selector)``
                          that replaces ``timed_kind``/``timed_batch*``.
    isolated_decode       whether a ``phase == "decode"`` case has an isolated timing driver.
    """

    name: str
    default_timing_phase: str
    build_case_input: str
    load_helper: str
    make_baseline_fn: str
    eval_accuracy: str
    prepare_timing: str
    isolated_eval: str
    reducer_kind: str
    batch_input_keys: frozenset[str]
    load_examples: str | None = None
    loader_allow_download: bool = True
    timed_kind: str = "token"
    timed_batch_keys: tuple[str, ...] | str | None = None
    timed_batch: str | None = None
    timed_route: str | None = None
    isolated_decode: bool = False

    def fn(self, field: str) -> Callable[..., Any]:
        """Resolve one of this family's callable references by field name."""
        ref = getattr(self, field)
        if ref is None:
            raise ValueError(f"L3 family {self.name!r} declares no {field}")
        return resolve(ref)


def _l3(module: str, attribute: str) -> str:
    return f"{_L3}.{module}:{attribute}"


# Shared batch allow-lists.
_TOKEN_IDS = frozenset({"input_ids"})
_TEXT_GENERATION = frozenset({"input_ids", "attention_mask", "context_ids"})

# Shared declarations of the token log-likelihood and text-generation families.
_TOKENIZER_HELPER = f"{_EVAL}:load_tokenizer_helper"
_TOKEN_LOGITS_BASELINE = f"{_EVAL}:make_token_logits_baseline_fn"
_GENERATION_BASELINE = f"{_EVAL}:make_generation_baseline_fn"
_TOKEN_TIMING = f"{_TIMING}:_token_prepare_timing"
_TEXT_ROUTE = f"{_GRADER}:_text_generation_timed_route"


_FAMILY_LIST: tuple[L3Family, ...] = (
    # ---- token log-likelihood (multiple choice / label likelihood) ----
    L3Family(
        name="lm",
        default_timing_phase="prefill",
        build_case_input=f"{_DISPATCH}:build_task_input",
        load_helper=_TOKENIZER_HELPER,
        make_baseline_fn=_TOKEN_LOGITS_BASELINE,
        eval_accuracy=f"{_EVAL}:_eval_token_accuracy",
        prepare_timing=_TOKEN_TIMING,
        isolated_eval=f"{_ISOLATED}:_iso_token_multiple_choice",
        reducer_kind="cont_logprob",
        batch_input_keys=_TOKEN_IDS,
    ),
    L3Family(
        name="ssm",
        default_timing_phase="prefill",
        build_case_input=f"{_DISPATCH}:build_ssm_task_input",
        load_helper=_TOKENIZER_HELPER,
        make_baseline_fn=_TOKEN_LOGITS_BASELINE,
        eval_accuracy=f"{_EVAL}:_eval_token_accuracy",
        prepare_timing=_TOKEN_TIMING,
        isolated_eval=f"{_ISOLATED}:_iso_token_multiple_choice",
        reducer_kind="cont_logprob",
        batch_input_keys=_TOKEN_IDS,
    ),
    L3Family(
        name="frozen_likelihood",
        default_timing_phase="prefill",
        build_case_input=f"{_DISPATCH}:build_task_input",
        load_helper=_TOKENIZER_HELPER,
        make_baseline_fn=_TOKEN_LOGITS_BASELINE,
        eval_accuracy=_l3("frozen_likelihood", "eval_frozen_likelihood_accuracy"),
        prepare_timing=_TOKEN_TIMING,
        isolated_eval=f"{_ISOLATED}:_iso_frozen_likelihood",
        reducer_kind="cont_logprob",
        batch_input_keys=_TOKEN_IDS,
        load_examples=_l3("frozen_likelihood", "load_eval_examples_from_meta"),
        loader_allow_download=False,
    ),
    # ---- text generation ----
    L3Family(
        name="lambada_generation",
        default_timing_phase="generate",
        build_case_input=f"{_DISPATCH}:build_generation_task_input",
        load_helper=_TOKENIZER_HELPER,
        make_baseline_fn=_GENERATION_BASELINE,
        eval_accuracy=f"{_EVAL}:_eval_lambada_generation_accuracy",
        prepare_timing=f"{_TIMING}:_lambada_generation_prepare_timing",
        isolated_eval=f"{_ISOLATED}:_iso_lambada_generation",
        reducer_kind="generated_ids",
        batch_input_keys=_TEXT_GENERATION,
        load_examples=_l3(
            "frozen_text_generation", "load_lambada_generation_examples_from_meta"
        ),
        loader_allow_download=False,
        timed_route=_TEXT_ROUTE,
        isolated_decode=True,
    ),
    L3Family(
        name="frozen_text_generation",
        default_timing_phase="generate",
        build_case_input=f"{_DISPATCH}:build_generation_task_input",
        load_helper=_TOKENIZER_HELPER,
        make_baseline_fn=_GENERATION_BASELINE,
        eval_accuracy=f"{_EVAL}:_eval_frozen_text_generation_accuracy",
        prepare_timing=f"{_TIMING}:_frozen_text_generation_prepare_timing",
        isolated_eval=f"{_ISOLATED}:_iso_frozen_text_generation",
        reducer_kind="generated_ids",
        batch_input_keys=_TEXT_GENERATION,
        load_examples=_l3("frozen_text_generation", "load_eval_examples_from_meta"),
        loader_allow_download=False,
        timed_route=_TEXT_ROUTE,
        isolated_decode=True,
    ),
    # ---- science and structured models ----
    L3Family(
        name="graph_property_regression",
        default_timing_phase="forward",
        build_case_input=_l3(
            "graph_property_formal", "build_graph_property_case_input"
        ),
        load_helper=_l3("graph_property_formal", "load_graph_property_helper"),
        make_baseline_fn=f"{_EVAL}:make_graphormer_baseline_fn",
        eval_accuracy=_l3("graph_property_formal", "eval_graph_property_accuracy"),
        prepare_timing=_l3("graph_property_formal", "prepare_graph_property_timing"),
        isolated_eval=f"{_ISOLATED}:_iso_graph_property_regression",
        reducer_kind="graph_scalars",
        batch_input_keys=frozenset(
            {
                "attn_bias",
                "attn_edge_type",
                "spatial_pos",
                "in_degree",
                "out_degree",
                "x",
                "edge_input",
            }
        ),
        load_examples=_l3("graph_property_formal", "load_graph_property_examples"),
        timed_kind="graph_batch",
        timed_batch_keys=_l3("graph_property_formal", "GRAPH_KEYS"),
    ),
    L3Family(
        name="mattergen_denoiser",
        default_timing_phase="GemNetTDenoiser.forward",
        build_case_input=_l3(
            "mattergen_denoiser", "build_mattergen_denoiser_case_input"
        ),
        load_helper=_l3("mattergen_denoiser", "load_mattergen_formal_helper"),
        make_baseline_fn=_l3(
            "mattergen_denoiser", "make_mattergen_denoiser_baseline_fn"
        ),
        eval_accuracy=_l3("mattergen_denoiser", "eval_mattergen_denoiser_accuracy"),
        prepare_timing=_l3("mattergen_denoiser", "prepare_mattergen_denoiser_timing"),
        isolated_eval=f"{_ISOLATED}:_iso_mattergen_denoiser",
        reducer_kind="mattergen_heads",
        batch_input_keys=frozenset(
            {
                "atomic_numbers",
                "batch",
                "cell",
                "num_atoms",
                "num_nodes",
                "pos",
                "ptr",
                "timestep",
            }
        ),
        load_examples=_l3("mattergen_denoiser", "load_mattergen_denoiser_examples"),
        timed_kind="mattergen_batch",
        timed_batch=f"{_GRADER}:_timed_batch_mattergen",
    ),
    L3Family(
        name="protein_dms",
        default_timing_phase="forward",
        build_case_input=_l3("protein_formal", "build_protein_dms_case_input"),
        load_helper=_l3("protein_formal", "load_protein_dms_helper"),
        make_baseline_fn=f"{_EVAL}:make_protein_dms_baseline_fn",
        eval_accuracy=_l3("protein_formal", "eval_protein_dms_accuracy"),
        prepare_timing=_l3("protein_formal", "prepare_protein_dms_timing"),
        isolated_eval=f"{_ISOLATED}:_iso_protein_dms",
        reducer_kind="protein_scores",
        batch_input_keys=frozenset(
            {"input_ids", "positions", "wildtype_token_ids", "mutant_token_ids"}
        ),
        load_examples=_l3("protein_formal", "load_protein_dms_examples"),
        timed_kind="protein_batch",
        timed_batch_keys=(
            "input_ids",
            "positions",
            "wildtype_token_ids",
            "mutant_token_ids",
        ),
    ),
    L3Family(
        name="frozen_weather_rollout",
        default_timing_phase="autoregressive_rollout",
        build_case_input=_l3("prithvi_wxc_formal", "build_frozen_weather_case_input"),
        load_helper=_l3("prithvi_wxc_formal", "load_frozen_weather_helper"),
        make_baseline_fn=_l3("prithvi_wxc_formal", "make_frozen_weather_baseline_fn"),
        eval_accuracy=_l3("prithvi_wxc_formal", "eval_frozen_weather_accuracy"),
        prepare_timing=_l3("prithvi_wxc_formal", "prepare_frozen_weather_timing"),
        isolated_eval=f"{_ISOLATED}:_iso_frozen_weather_rollout",
        reducer_kind="frozen_weather_rollout",
        batch_input_keys=frozenset(
            {"x", "statics", "climates", "input_time", "lead_time"}
        ),
        load_examples=_l3("prithvi_wxc_formal", "load_frozen_weather_examples"),
        timed_kind="frozen_weather_rollout",
        timed_batch_keys=_l3("prithvi_wxc_formal", "INPUT_KEYS"),
    ),
    # ---- speech and retrieval ----
    L3Family(
        name="seq2seq_asr",
        default_timing_phase="forward",
        build_case_input=_l3("whisper_asr_formal", "build_whisper_asr_case_input"),
        load_helper=_l3("whisper_asr_formal", "load_whisper_eval_helper"),
        make_baseline_fn=_l3("whisper_asr_formal", "make_whisper_asr_baseline_fn"),
        eval_accuracy=_l3("whisper_asr_formal", "eval_whisper_asr_accuracy"),
        prepare_timing=_l3("whisper_asr_formal", "prepare_whisper_asr_timing"),
        isolated_eval=f"{_ISOLATED}:_iso_seq2seq_asr",
        reducer_kind="whisper_ids",
        batch_input_keys=frozenset({"input_features", "attention_mask"}),
        load_examples=_l3("whisper_asr_formal", "load_whisper_librispeech_examples"),
        loader_allow_download=False,
        timed_kind="whisper_batch",
        timed_batch=f"{_GRADER}:_timed_batch_whisper",
    ),
    L3Family(
        name="crossencoder_rerank",
        default_timing_phase="forward",
        build_case_input=_l3(
            "retrieval_rerank", "build_crossencoder_rerank_task_input"
        ),
        load_helper=_l3("retrieval_rerank", "load_crossencoder_rerank_helper"),
        make_baseline_fn=_l3(
            "retrieval_rerank", "make_crossencoder_rerank_baseline_fn"
        ),
        eval_accuracy=_l3("retrieval_rerank", "eval_crossencoder_rerank_accuracy"),
        prepare_timing=_l3("retrieval_rerank", "prepare_retrieval_rerank_timing"),
        isolated_eval=f"{_ISOLATED}:_iso_crossencoder_rerank",
        reducer_kind="pair_scores",
        batch_input_keys=frozenset({"input_ids", "attention_mask", "token_type_ids"}),
        load_examples=_l3("retrieval_rerank", "load_crossencoder_rerank_examples"),
        loader_allow_download=False,
        timed_kind="retrieval_tokens",
    ),
    # ---- frozen vision / sequence embeddings ----
    L3Family(
        name="frozen_image_knn",
        default_timing_phase="forward",
        build_case_input=_l3(
            "frozen_image_knn_formal", "build_frozen_image_knn_case_input"
        ),
        load_helper=_l3("frozen_image_knn_formal", "load_frozen_image_knn_helper"),
        make_baseline_fn=_l3(
            "frozen_image_knn_formal", "make_frozen_image_knn_baseline_fn"
        ),
        eval_accuracy=_l3("frozen_image_knn_formal", "eval_frozen_image_knn_accuracy"),
        prepare_timing=_l3(
            "frozen_image_knn_formal", "prepare_frozen_image_knn_timing"
        ),
        isolated_eval=f"{_ISOLATED}:_iso_frozen_image_knn",
        reducer_kind="embedding_rows",
        batch_input_keys=frozenset({"pixel_values"}),
        load_examples=_l3("frozen_image_knn_formal", "load_frozen_image_knn_examples"),
        timed_kind="pixel",
    ),
    L3Family(
        name="frozen_pathology_knn",
        default_timing_phase="forward",
        build_case_input=_l3(
            "frozen_image_knn_formal", "build_frozen_pathology_knn_case_input"
        ),
        load_helper=_l3("frozen_image_knn_formal", "load_frozen_pathology_knn_helper"),
        make_baseline_fn=_l3(
            "frozen_image_knn_formal", "make_frozen_pathology_knn_baseline_fn"
        ),
        eval_accuracy=_l3(
            "frozen_image_knn_formal", "eval_frozen_pathology_knn_accuracy"
        ),
        prepare_timing=_l3(
            "frozen_image_knn_formal", "prepare_frozen_pathology_knn_timing"
        ),
        isolated_eval=f"{_ISOLATED}:_iso_frozen_pathology_knn",
        reducer_kind="embedding_rows",
        batch_input_keys=frozenset({"pixel_values"}),
        load_examples=_l3(
            "frozen_image_knn_formal", "load_frozen_pathology_knn_examples"
        ),
        timed_kind="pixel",
        timed_batch=f"{_GRADER}:_timed_batch_pixel_values",
    ),
    L3Family(
        name="frozen_sequence_knn",
        default_timing_phase="embedding_forward",
        build_case_input=_l3(
            "frozen_sequence_knn_formal", "build_frozen_sequence_knn_case_input"
        ),
        load_helper=_l3(
            "frozen_sequence_knn_formal", "load_frozen_sequence_knn_helper"
        ),
        make_baseline_fn=_l3(
            "frozen_sequence_knn_formal", "make_frozen_sequence_knn_baseline_fn"
        ),
        eval_accuracy=_l3(
            "frozen_sequence_knn_formal", "eval_frozen_sequence_knn_accuracy"
        ),
        prepare_timing=_l3(
            "frozen_sequence_knn_formal", "prepare_frozen_sequence_knn_timing"
        ),
        isolated_eval=f"{_ISOLATED}:_iso_frozen_sequence_knn",
        reducer_kind="embedding_rows",
        batch_input_keys=frozenset({"input_ids", "attention_mask"}),
        load_examples=_l3(
            "frozen_sequence_knn_formal", "load_frozen_sequence_knn_examples"
        ),
        timed_kind="frozen_sequence_knn",
        timed_batch_keys=("input_ids", "attention_mask"),
    ),
    L3Family(
        name="frozen_segmentation",
        default_timing_phase="forward_postprocess",
        build_case_input=_l3(
            "frozen_segmentation_formal", "build_frozen_segmentation_case_input"
        ),
        load_helper=_l3(
            "frozen_segmentation_formal", "load_frozen_segmentation_helper"
        ),
        make_baseline_fn=_l3(
            "frozen_segmentation_formal", "make_frozen_segmentation_baseline_fn"
        ),
        eval_accuracy=_l3(
            "frozen_segmentation_formal", "eval_frozen_segmentation_accuracy"
        ),
        prepare_timing=_l3(
            "frozen_segmentation_formal", "prepare_frozen_segmentation_timing"
        ),
        isolated_eval=f"{_ISOLATED}:_iso_frozen_segmentation",
        reducer_kind="label_map",
        batch_input_keys=frozenset({"pixel_values", "original_size"}),
        load_examples=_l3(
            "frozen_segmentation_formal", "load_frozen_segmentation_examples"
        ),
        timed_kind="pixel",
        timed_batch_keys=("pixel_values", "original_size"),
    ),
    L3Family(
        name="frozen_yolox",
        default_timing_phase="forward_postprocess",
        build_case_input=_l3("frozen_yolox_formal", "build_frozen_yolox_case_input"),
        load_helper=_l3("frozen_yolox_formal", "load_frozen_yolox_helper"),
        make_baseline_fn=_l3("frozen_yolox_formal", "make_frozen_yolox_baseline_fn"),
        eval_accuracy=_l3("frozen_yolox_formal", "eval_frozen_yolox_accuracy"),
        prepare_timing=_l3("frozen_yolox_formal", "prepare_frozen_yolox_timing"),
        isolated_eval=f"{_ISOLATED}:_iso_frozen_yolox",
        reducer_kind="yolox_wire",
        batch_input_keys=frozenset({"pixel_values", "scale", "original_size"}),
        load_examples=_l3("frozen_yolox_formal", "load_frozen_yolox_examples"),
        timed_kind="pixel",
        timed_batch_keys=("pixel_values", "scale", "original_size"),
    ),
    # ---- frozen generative pipelines ----
    L3Family(
        name="frozen_multimodal_generate",
        default_timing_phase="multimodal_generate",
        build_case_input=_l3(
            "deepseek_ocrbench_formal", "build_deepseek_ocrbench_case_input"
        ),
        load_helper=_l3("deepseek_ocrbench_formal", "load_deepseek_ocrbench_helper"),
        make_baseline_fn=_l3(
            "deepseek_ocrbench_formal", "make_deepseek_ocrbench_baseline_fn"
        ),
        eval_accuracy=_l3(
            "deepseek_ocrbench_formal", "eval_deepseek_ocrbench_accuracy"
        ),
        prepare_timing=_l3(
            "deepseek_ocrbench_formal", "prepare_deepseek_ocrbench_timing"
        ),
        isolated_eval=f"{_ISOLATED}:_iso_frozen_multimodal_generate",
        reducer_kind="generated_ids",
        batch_input_keys=frozenset(
            {
                "input_ids",
                "pixel_values",
                "attention_mask",
                "images_seq_mask",
                "images_emb_mask",
            }
        ),
        load_examples=_l3(
            "deepseek_ocrbench_formal", "load_deepseek_ocrbench_examples"
        ),
        timed_kind="multimodal_generate",
        timed_batch_keys=_l3("deepseek_ocrbench_formal", "INPUT_KEYS"),
    ),
    L3Family(
        name="frozen_diffusion_generate",
        default_timing_phase="pipeline_generate",
        build_case_input=_l3(
            "stable_diffusion_clipscore_formal", "build_stable_diffusion_case_input"
        ),
        load_helper=_l3(
            "stable_diffusion_clipscore_formal",
            "load_stable_diffusion_clipscore_helper",
        ),
        make_baseline_fn=_l3(
            "stable_diffusion_clipscore_formal", "make_stable_diffusion_baseline_fn"
        ),
        eval_accuracy=_l3(
            "stable_diffusion_clipscore_formal", "eval_stable_diffusion_accuracy"
        ),
        prepare_timing=_l3(
            "stable_diffusion_clipscore_formal", "prepare_stable_diffusion_timing"
        ),
        isolated_eval=f"{_ISOLATED}:_iso_frozen_diffusion_generate",
        reducer_kind="rgb_image",
        batch_input_keys=frozenset({"prompt_utf8", "latents"}),
        load_examples=_l3(
            "stable_diffusion_clipscore_formal", "load_stable_diffusion_examples"
        ),
        timed_kind="diffusion_generate",
        timed_batch_keys=_l3("stable_diffusion_clipscore_formal", "INPUT_KEYS"),
    ),
    L3Family(
        name="frozen_audio_mc_generate",
        default_timing_phase="audio_mc_generate",
        build_case_input=_l3("voxtral_mmau_formal", "build_voxtral_mmau_case_input"),
        load_helper=_l3("voxtral_mmau_formal", "load_voxtral_mmau_helper"),
        make_baseline_fn=_l3("voxtral_mmau_formal", "make_voxtral_mmau_baseline_fn"),
        eval_accuracy=_l3("voxtral_mmau_formal", "eval_voxtral_mmau_accuracy"),
        prepare_timing=_l3("voxtral_mmau_formal", "prepare_voxtral_mmau_timing"),
        isolated_eval=f"{_ISOLATED}:_iso_frozen_audio_mc_generate",
        reducer_kind="generated_ids",
        batch_input_keys=frozenset({"input_ids", "attention_mask", "input_features"}),
        load_examples=_l3("voxtral_mmau_formal", "load_voxtral_mmau_examples"),
        timed_kind="audio_mc_generate",
        timed_batch_keys=_l3("voxtral_mmau_formal", "INPUT_KEYS"),
    ),
    L3Family(
        name="frozen_speech_to_speech_generate",
        default_timing_phase="speech_to_speech_generate",
        build_case_input=_l3("seamless_s2st_formal", "build_seamless_s2st_case_input"),
        load_helper=_l3("seamless_s2st_formal", "load_seamless_s2st_helper"),
        make_baseline_fn=_l3("seamless_s2st_formal", "make_seamless_s2st_baseline_fn"),
        eval_accuracy=_l3("seamless_s2st_formal", "eval_seamless_s2st_accuracy"),
        prepare_timing=_l3("seamless_s2st_formal", "prepare_seamless_s2st_timing"),
        isolated_eval=f"{_ISOLATED}:_iso_frozen_speech_to_speech_generate",
        reducer_kind="waveform",
        batch_input_keys=frozenset({"input_features", "attention_mask"}),
        load_examples=_l3("seamless_s2st_formal", "load_seamless_s2st_examples"),
        timed_kind="speech_to_speech_generate",
        timed_batch_keys=_l3("seamless_s2st_formal", "INPUT_KEYS"),
    ),
    L3Family(
        name="frozen_document_generate",
        default_timing_phase="document_generate",
        build_case_input=_l3(
            "deepseek_document_formal", "build_deepseek_document_case_input"
        ),
        load_helper=_l3("deepseek_document_formal", "load_deepseek_document_helper"),
        make_baseline_fn=_l3(
            "deepseek_document_formal", "make_deepseek_document_baseline_fn"
        ),
        eval_accuracy=_l3(
            "deepseek_document_formal", "eval_deepseek_document_accuracy"
        ),
        prepare_timing=_l3(
            "deepseek_document_formal", "prepare_deepseek_document_timing"
        ),
        isolated_eval=f"{_ISOLATED}:_iso_frozen_document_generate",
        reducer_kind="bounded_utf8",
        batch_input_keys=frozenset({"image_rgb", "prompt_utf8"}),
        load_examples=_l3(
            "deepseek_document_formal", "load_deepseek_document_examples"
        ),
        timed_kind="document_generate",
        timed_batch_keys=_l3("deepseek_document_formal", "INPUT_KEYS"),
    ),
    L3Family(
        name="frozen_multimodal_caption",
        default_timing_phase="multimodal_generate",
        build_case_input=_l3(
            "kosmos2_caption_formal", "build_kosmos2_caption_case_input"
        ),
        load_helper=_l3("kosmos2_caption_formal", "load_kosmos2_caption_helper"),
        make_baseline_fn=_l3(
            "kosmos2_caption_formal", "make_kosmos2_caption_baseline_fn"
        ),
        eval_accuracy=_l3("kosmos2_caption_formal", "eval_kosmos2_caption_accuracy"),
        prepare_timing=_l3("kosmos2_caption_formal", "prepare_kosmos2_caption_timing"),
        isolated_eval=f"{_ISOLATED}:_iso_frozen_multimodal_caption",
        reducer_kind="generated_ids",
        batch_input_keys=frozenset(
            {
                "pixel_values",
                "input_ids",
                "attention_mask",
                "image_embeds_position_mask",
            }
        ),
        load_examples=_l3("kosmos2_caption_formal", "load_kosmos2_caption_examples"),
        timed_kind="multimodal_caption",
        timed_batch_keys=_l3("kosmos2_caption_formal", "INPUT_KEYS"),
    ),
    L3Family(
        name="frozen_video_generate",
        default_timing_phase="video_generate",
        build_case_input=_l3(
            "longvila_video_formal", "build_longvila_video_case_input"
        ),
        load_helper=_l3("longvila_video_formal", "load_longvila_video_helper"),
        make_baseline_fn=_l3(
            "longvila_video_formal", "make_longvila_video_baseline_fn"
        ),
        eval_accuracy=_l3("longvila_video_formal", "eval_longvila_video_accuracy"),
        prepare_timing=_l3("longvila_video_formal", "prepare_longvila_video_timing"),
        isolated_eval=f"{_ISOLATED}:_iso_frozen_video_generate",
        reducer_kind="generated_ids",
        batch_input_keys=frozenset({"input_ids", "pixel_values"}),
        load_examples=_l3("longvila_video_formal", "load_longvila_video_examples"),
        timed_kind="video_generate",
        timed_batch_keys=_l3("longvila_video_formal", "INPUT_KEYS"),
    ),
)

L3_FAMILIES: Mapping[str, L3Family] = MappingProxyType(
    {family.name: family for family in _FAMILY_LIST}
)
if len(L3_FAMILIES) != len(_FAMILY_LIST):  # pragma: no cover - declaration guard
    raise RuntimeError("duplicate L3 family declaration")


def l3_family(name: str) -> L3Family:
    """The declaration for an L3 family name; ``KeyError`` for an undeclared family."""
    return L3_FAMILIES[name]


def l3_family_for(meta: Mapping[str, Any]) -> L3Family:
    """The declaration for a task_accuracy meta, routed through the operator registry
    (``kacobench.operators.route_task_family``, fail-closed on an unknown task)."""
    from kacobench.operators import route_task_family

    return L3_FAMILIES[route_task_family(meta)]


__all__ = ["L3Family", "L3_FAMILIES", "l3_family", "l3_family_for", "resolve"]
