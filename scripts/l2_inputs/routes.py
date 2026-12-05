# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Execution routes for L2 input preparation.

Each formal source package maps to exactly one executable capture route.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


# Runtime exceptions are deliberately closed-world.  Ordinary sources always
# execute under the validated L3 profile that launched the unified CLI.
RUNTIME_EXCEPTION_CONFIG = {
    "transformers_4_46": "transformers_4_46_python",
    "octo_jax": "octo_jax_python",
}


@dataclass(frozen=True)
class SourceMaterializer:
    """Display identity of one L2 source slot; execution lives in PACKAGE_EXECUTION_ROUTES."""

    source_slot: str
    source_batch: str


SOURCE_MATERIALIZERS: Mapping[str, SourceMaterializer] = {
    "A1": SourceMaterializer("A1", "Whisper"),
    "A2": SourceMaterializer("A2", "Voxtral"),
    "A3": SourceMaterializer("A3", "SeamlessM4T-v2"),
    "B1": SourceMaterializer("B1", "DNABERT"),
    "B2": SourceMaterializer("B2", "ESM-1v"),
    "B3": SourceMaterializer("B3", "ProtGPT2"),
    "C1": SourceMaterializer("C1", "Graphormer"),
    "C2": SourceMaterializer("C2", "MatterGen"),
    "E1": SourceMaterializer("E1", "Prithvi-WxC"),
    "H1": SourceMaterializer("H1", "EXAONE-Path"),
    "M1-1": SourceMaterializer("M1-1", "DeepSeek-OCR"),
    "M1-2": SourceMaterializer("M1-2", "Kosmos-2"),
    "R1": SourceMaterializer("R1", "Octo"),
    "T1-1": SourceMaterializer("T1-1", "Qwen3.5"),
    "T1-2": SourceMaterializer("T1-2", "Mamba-2.8B"),
    "T1-3": SourceMaterializer("T1-3", "OPT-125M"),
    "T2-1": SourceMaterializer("T2-1", "Granite-4.0-H"),
    "T2-2": SourceMaterializer("T2-2", "GPT-Neo-2.7B"),
    "T3-2": SourceMaterializer("T3-2", "Qwen-1.8B"),
    "T4-1": SourceMaterializer("T4-1", "EXAONE-4"),
    "T4-2": SourceMaterializer("T4-2", "Mistral-7B"),
    "T6": SourceMaterializer("T6", "BGE"),
    "V1": SourceMaterializer("V1", "DeepSeek-VL"),
    "V2": SourceMaterializer("V2", "YOLOX"),
    "V3": SourceMaterializer("V3", "InternImage"),
    "V4": SourceMaterializer("V4", "DINOv2"),
    "V5": SourceMaterializer("V5", "Stable-Diffusion-v1.4"),
    "VD1": SourceMaterializer("VD1", "LongVILA"),
}


def source_slot(source_id: str) -> str:
    return source_id.split(":", 1)[0]


@dataclass(frozen=True)
class PackageExecutionRoute:
    """One exact executable route behind the unified materialization CLI."""

    route_id: str
    source_slot: str
    script: str
    package_ids: frozenset[str]
    config_arguments: tuple[tuple[str, str], ...] = ()
    repo_arguments: tuple[tuple[str, str], ...] = ()
    environment_config: tuple[tuple[str, str], ...] = ()
    fixed_environment: tuple[tuple[str, str], ...] = ()
    path_prepend_config: tuple[str, ...] = ()
    library_path_prepend_config: tuple[str, ...] = ()
    runtime_exception: str | None = None
    current_python_arguments: tuple[str, ...] = ()

    @property
    def required_config(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                [
                    *(key for _flag, key in self.config_arguments),
                    *(key for _name, key in self.environment_config),
                    *self.path_prepend_config,
                    *self.library_path_prepend_config,
                    *(
                        (RUNTIME_EXCEPTION_CONFIG[self.runtime_exception],)
                        if self.runtime_exception
                        else ()
                    ),
                ]
            )
        )

    @property
    def required_paths(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                [
                    *(key for _flag, key in self.config_arguments),
                    *(key for _name, key in self.environment_config),
                    *self.path_prepend_config,
                    *self.library_path_prepend_config,
                    *(
                        (RUNTIME_EXCEPTION_CONFIG[self.runtime_exception],)
                        if self.runtime_exception
                        else ()
                    ),
                ]
            )
        )


def _ids(*values: str) -> frozenset[str]:
    return frozenset(values)


# Package-level routes are intentionally explicit.  Two packages from one
# source can require different capture entry points (for example A3 and V3).
PACKAGE_EXECUTION_ROUTES: tuple[PackageExecutionRoute, ...] = (
    PackageExecutionRoute(
        "t3_2_qwen18_core_ffn",
        "T3-2",
        "scripts/l2_inputs/prepare_qwen18_attention_ffn.py",
        _ids(
            "qwen18_multi_head_prefill_bf16_v1_panel_v1",
            "qwen18_multi_head_decode_short_bf16_v1_panel_v1",
            "qwen18_multi_head_decode_long_bf16_v1_panel_v1",
            "qwen18_t3_2_swiglu_feed_forward_separate_gate_up_bf16_v1_panel_v1",
        ),
        (("--data-root", "data_root"), ("--checkpoint-cache", "checkpoint_cache")),
        repo_arguments=(
            ("--repo-root", "."),
            (
                "--meta",
                "cases/l3/text/qwen_cnndm_summarization_joint/cnndm_test_stratified_512/meta.json",
            ),
        ),
        runtime_exception="transformers_4_46",
    ),
    PackageExecutionRoute(
        "t3_2_qwen18_projected_composite",
        "T3-2",
        "scripts/l2_inputs/prepare_qwen18_decoder.py",
        _ids(
            "qwen18_t3_2_projected_rope_gqa_prefill_packed_qkv_mha_bf16_v2_panel_v1",
            "qwen18_t3_2_projected_rope_gqa_decode_cache_update_packed_qkv_mha_bf16_v2_panel_v1",
            "qwen18_t3_2_decoder_layer_prefill_short_bf16_v1_panel_v1",
            "qwen18_t3_2_decoder_layer_decode_short_bf16_v1_panel_v1",
            "qwen18_t3_2_decoder_layer_prefill_medium_bf16_v1_panel_v1",
            "qwen18_t3_2_decoder_layer_decode_medium_bf16_v1_panel_v1",
            "qwen18_t3_2_decoder_layer_prefill_long_bf16_v1_panel_v1",
            "qwen18_t3_2_decoder_layer_decode_long_bf16_v1_panel_v1",
        ),
        (("--data-root", "data_root"), ("--checkpoint-cache", "checkpoint_cache")),
        repo_arguments=(
            ("--repo-root", "."),
            (
                "--meta",
                "cases/l3/text/qwen_cnndm_summarization_joint/cnndm_test_stratified_512/meta.json",
            ),
        ),
        runtime_exception="transformers_4_46",
    ),
    PackageExecutionRoute(
        "t4_2_mistral7b",
        "T4-2",
        "scripts/l2_inputs/prepare_mistral7b.py",
        _ids(
            "mistral7b_t4_2_projected_rope_gqa_prefill_separate_qkv_gqa_bf16_v1_panel_v1",
            "mistral7b_t4_2_projected_rope_gqa_decode_cache_update_separate_qkv_gqa_bf16_v1_panel_v1",
        ),
        (("--data-root", "data_root"), ("--checkpoint-cache", "checkpoint_cache")),
        repo_arguments=(
            (
                "--meta",
                "cases/l3/text/mistral_gsm8k_prefill/gsm8k_test_full_1319/meta.json",
            ),
        ),
    ),
    PackageExecutionRoute(
        "t4_1_exaone4",
        "T4-1",
        "scripts/l2_inputs/prepare_exaone4.py",
        _ids(
            "exaone4_projected_qknorm_gqa_prefill_normalized_heads_bf16_v1_panel_v1",
            "exaone4_projected_qknorm_gqa_decode_single_token_normalized_heads_bf16_v1_panel_v1",
        ),
        (("--data-root", "data_root"), ("--checkpoint-cache", "checkpoint_cache")),
        repo_arguments=(
            ("--repo-root", "."),
            (
                "--meta",
                "cases/l3/text/exaone_humaneval_prefill/humaneval_official_full_164/meta.json",
            ),
        ),
    ),
    PackageExecutionRoute(
        "v2_yolox",
        "V2",
        "scripts/l2_inputs/prepare_yolox.py",
        _ids(
            "yolox_split_transform_merge_block_four_bottleneck_stage_fp32_v1_panel_v1",
            "yolox_split_transform_merge_block_twelve_bottleneck_stage_fp32_v1_panel_v1",
            "yolox_upsample_concat_fusion_four_bottleneck_pyramid_fp32_v1_panel_v1",
        ),
        (
            ("--source-root", "source_root"),
            ("--checkpoint", "checkpoint"),
            ("--data-root", "data_root"),
        ),
        repo_arguments=(
            ("--repo-root", "."),
            ("--meta", "cases/l3/vision/yolox_x_coco/full/meta.json"),
        ),
    ),
    PackageExecutionRoute(
        "b1_dnabert",
        "B1",
        "scripts/l2_inputs/prepare_dnabert.py",
        _ids(
            "dnabert_core_bidirectional_self_attention_plain_encode_fp32_v2_panel_v1",
            "dnabert_module_bidirectional_mha_postnorm_source_fp32_v2_panel_v1",
            "dnabert_b1_gelu_feed_forward_exact_gelu_panel_v1",
            "dnabert_b1_postnorm_gelu_encoder_single_sequence_fp32_v1_panel_v1",
        ),
        (("--checkpoint", "checkpoint"), ("--input-root", "input_root")),
        repo_arguments=(("--repo-root", "."),),
    ),
    PackageExecutionRoute(
        "t6_bge",
        "T6",
        "scripts/l2_inputs/prepare_bge.py",
        _ids(
            "bge_t6_core_bidirectional_self_attention_plain_encode_fp32_v1_panel_v1",
            "bge_t6_module_bidirectional_mha_postnorm_source_fp32_v1_panel_v1",
            "bge_t6_gelu_feed_forward_exact_gelu_fp32_v1_panel_v1",
            "bge_t6_postnorm_gelu_encoder_masked_batched_fp32_v1_panel_v1",
        ),
        (("--checkpoint-cache", "checkpoint_cache"),),
        repo_arguments=(
            ("--repo-root", "."),
            ("--meta", "cases/l3/text/bge_trec_covid_reranking/full/meta.json"),
        ),
        environment_config=(("KACO_DATASET_CACHE", "data_root"),),
    ),
    PackageExecutionRoute(
        "c1_graphormer",
        "C1",
        "scripts/l2_inputs/prepare_graphormer.py",
        _ids(
            "graphormer_structural_bias_real_graph_fp32_v1_panel_v1",
            "graphormer_bidirectional_core_fp32_v1_panel_v1",
            "graphormer_c1_gelu_feed_forward_exact_fp32_v1_panel_v1",
            "graphormer_c1_postnorm_encoder_fp32_v1_panel_v1",
        ),
        (
            ("--data-root", "data_root"),
            ("--checkpoint-cache", "checkpoint_cache"),
        ),
        repo_arguments=(
            (
                "--meta",
                "cases/l3/chemistry_materials/graphormer_pcqm4mv2/full/meta.json",
            ),
        ),
    ),
    PackageExecutionRoute(
        "e1_prithvi_wxc",
        "E1",
        "scripts/l2_inputs/prepare_prithvi_wxc.py",
        _ids(
            "prithvi_wxc_e1_bidirectional_self_attention_plain_encode_panel_v1",
            "prithvi_wxc_e1_gelu_feed_forward_exact_gelu_panel_v1",
            "prithvi_wxc_e1_prenorm_bidirectional_mha_fused_qkv_bias_free_local_axis_panel_v1",
            "prithvi_wxc_e1_prenorm_bidirectional_mha_fused_qkv_bias_free_global_axis_panel_v1",
            "prithvi_wxc_e1_prenorm_gelu_encoder_layer_fused_qkv_bias_free_local_axis_panel_v1",
            "prithvi_wxc_e1_prenorm_gelu_encoder_layer_fused_qkv_bias_free_global_axis_panel_v1",
        ),
        (
            ("--checkpoint", "checkpoint"),
            ("--config", "config"),
            ("--data-root", "data_root"),
            ("--inputs", "inputs"),
            ("--source-root", "source_root"),
        ),
        repo_arguments=(
            ("--meta", "cases/l3/earth_weather/prithvi_wxc_merra2/full/meta.json"),
            ("--formal-runtime-file", "kacobench/evaluation/l3/prithvi_wxc_formal.py"),
        ),
    ),
    PackageExecutionRoute(
        "h1_exaone_path",
        "H1",
        "scripts/l2_inputs/prepare_exaone_path.py",
        _ids(
            "exaone_path_bidirectional_core_fp32_v1_panel_v1",
            "exaone_path_h1_gelu_feed_forward_exact_gelu_fp32_v1_panel_v1",
            "exaone_path_h1_prenorm_fused_qkv_mha_fp32_v1_panel_v1",
            "exaone_path_h1_prenorm_gelu_encoder_fused_qkv_fp32_v1_panel_v1",
        ),
        (("--checkpoint-root", "checkpoint_root"), ("--data-root", "data_root")),
        repo_arguments=(
            ("--repo-root", "."),
            ("--meta", "cases/l3/health_pathology/exaone_path_pcam/full/meta.json"),
        ),
    ),
    PackageExecutionRoute(
        "b3_protgpt2",
        "B3",
        "scripts/l2_inputs/prepare_protgpt2.py",
        _ids(
            "protgpt2_b3_gelu_feed_forward_gelu_new_fp32_panel_v1",
            "protgpt2_b3_multi_head_prefill_fp32_panel_v1",
            "protgpt2_b3_projected_mha_prefill_packed_qkv_fp32_panel_v1",
        ),
        (("--checkpoint", "checkpoint"), ("--input-root", "input_root")),
    ),
    PackageExecutionRoute(
        "c2_mattergen",
        "C2",
        "scripts/l2_inputs/prepare_mattergen.py",
        _ids(
            "mattergen_c2_periodic_neighbor_triplet_topology_fp32_panel_v1",
            "mattergen_c2_radial_edge_modulated_neighbor_sum_fp32_panel_v1",
            "mattergen_c2_triplet_basis_conditioned_edge_interaction_fp32_panel_v1",
        ),
        (
            ("--checkpoint-dir", "checkpoint_dir"),
            ("--source-root", "source_root"),
            ("--data-root", "data_root"),
        ),
    ),
    PackageExecutionRoute(
        "t1_3_opt",
        "T1-3",
        "scripts/l2_inputs/prepare_opt125m.py",
        _ids(
            "opt125m_t1_3_projected_mha_decode_fp16_panel_v1",
            "opt125m_t1_3_projected_mha_prefill_fp16_panel_v1",
            "opt125m_t1_3_relu_feed_forward_long_prefill_fp16_panel_v1",
        ),
        (("--checkpoint-cache", "checkpoint_cache"), ("--data-root", "data_root")),
        repo_arguments=(("--repo-root", "."),),
    ),
    PackageExecutionRoute(
        "v4_dinov2",
        "V4",
        "scripts/l2_inputs/prepare_dinov2.py",
        _ids(
            "dinov2_v4_bidirectional_self_attention_plain_encode_fp32_v1_panel_v1",
            "dinov2_v4_prenorm_bidirectional_mha_layerscale_vision_encoder_hidden_fp32_v1_panel_v1",
            "dinov2_v4_layerscale_swiglu_encoder_block_vision_sequence_fp32_v1_panel_v1",
            "dinov2_v4_swiglu_feed_forward_fused_biased_fp32_v1_panel_v1",
        ),
        (("--checkpoint-cache", "checkpoint_cache"), ("--data-root", "data_root")),
        repo_arguments=(
            ("--repo-root", "."),
            ("--meta", "cases/l3/vision/dinov2_cifar100_knn/full/meta.json"),
        ),
    ),
    PackageExecutionRoute(
        "a1_whisper",
        "A1",
        "scripts/l2_inputs/prepare_whisper.py",
        _ids(
            "whisper_a1_bidirectional_self_attention_plain_encode_fp16_v1_panel_v1",
            "whisper_a1_cross_attention_fixed_kv_reuse_fp16_v1_panel_v1",
            "whisper_a1_gelu_feed_forward_exact_gelu_fp16_v1_panel_v1",
            "whisper_a1_multi_head_decode_long_kv_fp16_v1_panel_v1",
            "whisper_a1_multi_head_decode_short_kv_fp16_v1_panel_v1",
            "whisper_a1_multi_head_prefill_causal_sequence_fp16_v1_panel_v1",
            "whisper_a1_prenorm_bidirectional_mha_key_bias_free_fp16_v1_panel_v1",
            "whisper_a1_prenorm_gelu_encoder_layer_key_bias_free_fp16_v1_panel_v1",
            "whisper_a1_projected_mha_decode_cache_update_key_bias_free_fp16_v1_panel_v1",
        ),
        (("--data-root", "data_root"), ("--checkpoint-root", "checkpoint_root")),
        repo_arguments=(("--repo-root", "."),),
    ),
    PackageExecutionRoute(
        "a2_voxtral",
        "A2",
        "scripts/l2_inputs/prepare_voxtral.py",
        _ids(
            "voxtral_a2_grouped_query_decode_standard_scale_bf16_v1_panel_v1",
            "voxtral_a2_grouped_query_prefill_standard_scale_bf16_v1_panel_v1",
            "voxtral_a2_projected_rope_gqa_decode_cache_update_separate_qkv_gqa_bf16_v1_panel_v1",
            "voxtral_a2_projected_rope_gqa_prefill_separate_qkv_gqa_bf16_v1_panel_v1",
            "voxtral_a2_swiglu_feed_forward_separate_gate_up_bf16_v1_panel_v1",
            "voxtral_a2_temporal_pack_projector_four_step_pack_bf16_v1_panel_v1",
        ),
        (("--data-root", "data_root"), ("--checkpoint-root", "checkpoint_root")),
        repo_arguments=(("--repo-root", "."),),
    ),
    PackageExecutionRoute(
        "a3_seamless_encoder",
        "A3",
        "scripts/l2_inputs/prepare_seamless_encoder.py",
        _ids(
            "seamless_a3_ffn_attention_conv_ffn_block_speech_sequence_fp32_v1_panel_v1",
            "seamless_a3_strided_attention_adapter_subsampled_sequence_fp32_v1_panel_v1",
        ),
        (("--checkpoint-dir", "checkpoint_dir"),),
        repo_arguments=(
            ("--meta", "cases/l3/audio/seamless_m4t_fleurs_s2st/full/meta.json"),
            ("--repo-root", "."),
        ),
        environment_config=(("KACO_DATASET_CACHE", "data_root"),),
    ),
    PackageExecutionRoute(
        "a3_seamless_review",
        "A3",
        "scripts/l2_inputs/prepare_seamless_generation.py",
        _ids(
            "seamless_a3_cross_attention_decoder_layer_batched_decode_fp32_v1_panel_v1",
            "seamless_a3_duration_sequence_expansion_length_cropped_after_expansion_fp32_v1_panel_v1",
            "seamless_a3_duration_sequence_expansion_masked_zero_duration_fp32_v1_panel_v1",
            "seamless_a3_prenorm_projected_cross_attention_encoder_decoder_branch_fp32_v1_panel_v1",
            "seamless_a3_strided_conv_glu_branch_gated_conv_path_fp32_v1_panel_v1",
        ),
        (("--checkpoint-dir", "checkpoint_dir"),),
        repo_arguments=(
            ("--meta", "cases/l3/audio/seamless_m4t_fleurs_s2st/full/meta.json"),
            ("--repo-root", "."),
        ),
        environment_config=(("KACO_DATASET_CACHE", "data_root"),),
    ),
    PackageExecutionRoute(
        "b2_esm1v",
        "B2",
        "scripts/l2_inputs/prepare_esm1v.py",
        _ids(
            "esm1v_b2_prenorm_bidirectional_mha_separate_qkv_all_bias_panel_v1",
            "esm1v_b2_prenorm_gelu_encoder_layer_separate_qkv_all_bias_panel_v1",
        ),
        (("--checkpoint", "checkpoint"), ("--data-root", "data_root")),
        repo_arguments=(("--repo-root", "."),),
    ),
    PackageExecutionRoute(
        "m1_1_deepseek_ocr",
        "M1-1",
        "scripts/l2_inputs/prepare_deepseek_ocr.py",
        _ids(
            "deepseek_ocr_m1_1_decomposed_2d_relative_position_attention_compact_grid_bf16_autocast_v1_panel_v1",
            "deepseek_ocr_m1_1_decomposed_2d_relative_position_attention_windowed_nondivisible_grid_bf16_autocast_v1_panel_v1",
            "deepseek_ocr_m1_1_routed_expert_mixture_top6_nonrenormalized_mixed_v1_panel_v1",
            "deepseek_ocr_m1_1_routed_expert_mixture_with_shared_branch_top6_nonrenormalized_packed_shared_mixed_v1_panel_v1",
            "deepseek_ocr_m1_1_two_stage_stride2_feature_compression_compact_grid_bf16_autocast_v1_panel_v1",
        ),
        (
            ("--data-root", "data_root"),
            ("--checkpoint-dir", "checkpoint_dir"),
            ("--source-dir", "source_dir"),
        ),
        repo_arguments=(("--case", "cases/l3/multimodal/deepseek_ocr_olmocr/full"),),
        path_prepend_config=("poppler_bin",),
        library_path_prepend_config=("poppler_lib", "poppler_root_lib"),
        runtime_exception="transformers_4_46",
    ),
    PackageExecutionRoute(
        "m1_2_kosmos_resampler",
        "M1-2",
        "scripts/l2_inputs/prepare_kosmos2_resampler.py",
        _ids(
            "kosmos2_latent_query_cross_attention_resampler_fixed_latents_fp32_v1_panel_v1"
        ),
        (("--data-root", "data_root"), ("--checkpoint-cache", "checkpoint_cache")),
        repo_arguments=(
            (
                "--meta",
                "cases/l3/multimodal/kosmos2_coco_captioning/panel_1000/meta.json",
            ),
        ),
    ),
    PackageExecutionRoute(
        "m1_2_kosmos_decoder",
        "M1-2",
        "scripts/l2_inputs/prepare_kosmos2.py",
        _ids(
            "kosmos2_gelu_feed_forward_with_layernorm_compact_sequence_fp32_v1_panel_v1",
            "kosmos2_projected_innernorm_causal_mha_prefill_causal_sequence_fp32_v1_panel_v1",
            "kosmos2_projected_innernorm_causal_mha_decode_cache_update_fp32_v1_panel_v1",
        ),
        (("--data-root", "data_root"), ("--checkpoint-cache", "checkpoint_cache")),
        repo_arguments=(
            (
                "--meta",
                "cases/l3/multimodal/kosmos2_coco_captioning/panel_1000/meta.json",
            ),
        ),
    ),
    PackageExecutionRoute(
        "r1_octo",
        "R1",
        "scripts/l2_inputs/prepare_octo.py",
        _ids(
            "octo_r1_group_structured_causal_attention_task_observation_action_mask_fp32_v1_panel_v1",
            "octo_r1_weight_standardized_conv_groupnorm_relu_compact_stem_fp32_v1_panel_v1",
        ),
        (
            ("--checkpoint-dir", "checkpoint_dir"),
            ("--candidate-source", "candidate_source"),
            ("--input", "input"),
            ("--reference", "reference"),
        ),
        repo_arguments=(("--repo-root", "."),),
        environment_config=(("HF_HOME", "hf_home"),),
        fixed_environment=(
            (
                "XLA_FLAGS",
                "--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0",
            ),
        ),
        runtime_exception="octo_jax",
        current_python_arguments=("--package-python",),
    ),
    PackageExecutionRoute(
        "t1_1_qwen35",
        "T1-1",
        "scripts/l2_inputs/prepare_qwen35.py",
        _ids(
            "qwen_grouped_query_decode_standard_scale_bf16_v1_panel_v1",
            "qwen_grouped_query_prefill_standard_scale_bf16_v1_panel_v1",
            "qwen35_matrix_state_mixer_decode_bf16_v1_panel_v1",
            "qwen35_matrix_state_mixer_prefill_bf16_v1_panel_v1",
            "qwen35_matrix_state_update_bf16_v1_panel_v1",
            "qwen35_output_gated_projected_gqa_decode_bf16_v1_panel_v1",
            "qwen35_output_gated_projected_gqa_prefill_bf16_v1_panel_v1",
        ),
        (("--data-root", "data_root"), ("--checkpoint-cache", "checkpoint_cache")),
    ),
    PackageExecutionRoute(
        "t1_2_mamba",
        "T1-2",
        "scripts/l2_inputs/prepare_mamba.py",
        _ids(
            "mamba1_t1_2_channelwise_state_mixer_prefill_sequence_prefill_fp16_panel_v1",
            "mamba1_t1_2_channelwise_state_scan_input_dependent_channel_scan_fp16_panel_v1",
        ),
        (("--data-root", "data_root"),),
        repo_arguments=(("--repo-root", "."),),
        environment_config=(("KACO_CHECKPOINT_CACHE", "checkpoint_cache"),),
    ),
    PackageExecutionRoute(
        "t2_1_granite",
        "T2-1",
        "scripts/l2_inputs/prepare_granite4.py",
        _ids(
            "granite_grouped_query_decode_custom_scale_bf16_v1_panel_v1",
            "granite_grouped_query_prefill_custom_scale_bf16_v1_panel_v1",
            "granite4_headwise_state_mixer_decode_bf16_v1_panel_v1",
            "granite4_headwise_state_mixer_prefill_bf16_v1_panel_v1",
            "granite4_headwise_state_scan_bf16_v1_panel_v1",
            "granite4_projected_nope_gqa_decode_bf16_v1_panel_v1",
            "granite4_projected_nope_gqa_prefill_bf16_v1_panel_v1",
        ),
        (("--data-root", "data_root"), ("--checkpoint-cache", "checkpoint_cache")),
    ),
    PackageExecutionRoute(
        "t2_2_gptneo",
        "T2-2",
        "scripts/l2_inputs/prepare_gptneo.py",
        _ids("gptneo_t2_2_gelu_feed_forward_gelu_new_fp32_panel_v1"),
        (("--data-root", "data_root"),),
        repo_arguments=(("--repo-root", "."),),
        environment_config=(("KACO_CHECKPOINT_CACHE", "checkpoint_cache"),),
    ),
    PackageExecutionRoute(
        "v1_deepseek_vl",
        "V1",
        "scripts/l2_inputs/prepare_deepseek_vl.py",
        _ids(
            "deepseek_vl_v1_multi_head_decode_long_bf16_v1_panel_v1",
            "deepseek_vl_v1_multi_head_decode_short_bf16_v1_panel_v1",
            "deepseek_vl_v1_multi_head_prefill_bf16_v1_panel_v1",
            "deepseek_vl_v1_projected_rope_gqa_decode_cache_update_separate_qkv_mha_bf16_v1_panel_v1",
            "deepseek_vl_v1_projected_rope_gqa_prefill_separate_qkv_mha_bf16_v1_panel_v1",
        ),
        (
            ("--data-root", "data_root"),
            ("--checkpoint-dir", "checkpoint_dir"),
            ("--source-dir", "source_dir"),
        ),
        runtime_exception="transformers_4_46",
    ),
    PackageExecutionRoute(
        "v3_internimage_main",
        "V3",
        "scripts/l2_inputs/prepare_internimage.py",
        _ids(
            "internimage_v3_gelu_feed_forward_exact_gelu_fp32_v1_panel_v1",
            "internimage_v3_pyramid_pooling_fusion_compact_multiscale_fp32_v1_panel_v1",
        ),
        (
            ("--data-root", "data_root"),
            ("--checkpoint", "checkpoint"),
            ("--source-root", "source_root"),
        ),
        repo_arguments=(("--repo-root", "."),),
        fixed_environment=(("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python"),),
    ),
    PackageExecutionRoute(
        "v3_internimage_dcn",
        "V3",
        "scripts/l2_inputs/prepare_internimage_dcn.py",
        _ids(
            "internimage_v3_projected_deformable_sampling_module_dynamic_offset_grid_fp32_v1_panel_v1"
        ),
        (
            ("--data-root", "data_root"),
            ("--checkpoint", "checkpoint"),
            ("--source-root", "source_root"),
        ),
        repo_arguments=(("--repo-root", "."),),
        fixed_environment=(("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python"),),
    ),
    PackageExecutionRoute(
        "v5_stable_diffusion",
        "V5",
        "scripts/l2_inputs/prepare_stable_diffusion.py",
        _ids(
            "stable_diffusion_v5_multiscale_skip_feature_fusion_two_scale_features_panel_v1",
            "stable_diffusion_v5_time_conditioned_residual_conv_latent_feature_map_panel_v1",
        ),
        (("--checkpoint", "checkpoint"), ("--data-root", "data_root")),
        runtime_exception="transformers_4_46",
    ),
    PackageExecutionRoute(
        "vd1_longvila",
        "VD1",
        "scripts/l2_inputs/prepare_longvila.py",
        _ids(
            "longvila_vd1_grouped_query_decode_standard_scale_fp16_v1_panel_v1",
            "longvila_vd1_grouped_query_prefill_standard_scale_fp16_v1_panel_v1",
            "longvila_vd1_projected_rope_gqa_decode_cache_update_separate_qkv_gqa_fp16_v1_panel_v1",
            "longvila_vd1_projected_rope_gqa_prefill_separate_qkv_gqa_fp16_v1_panel_v1",
            "longvila_vd1_swiglu_feed_forward_separate_gate_up_fp16_v1_panel_v1",
        ),
        (
            ("--data-root", "data_root"),
            ("--checkpoint-dir", "checkpoint_dir"),
            ("--source-root", "source_root"),
        ),
        repo_arguments=(
            ("--meta", "cases/l3/video/longvila_msrvtt/full/meta.json"),
            ("--repo-root", "."),
        ),
        runtime_exception="transformers_4_46",
    ),
    PackageExecutionRoute(
        "vd1_longvila_projector",
        "VD1",
        "scripts/l2_inputs/prepare_longvila_projector.py",
        _ids(
            "longvila_vd1_spatial_2x2_token_downsample_projector_odd_edge_grid_fp16_v1_panel_v1",
        ),
        (
            ("--data-root", "data_root"),
            ("--checkpoint-dir", "checkpoint_dir"),
            ("--source-root", "source_root"),
        ),
        repo_arguments=(
            ("--meta", "cases/l3/video/longvila_msrvtt/full/meta.json"),
            ("--repo-root", "."),
        ),
        runtime_exception="transformers_4_46",
    ),
)


def package_execution_route(package_id: str) -> PackageExecutionRoute | None:
    matches = [
        route for route in PACKAGE_EXECUTION_ROUTES if package_id in route.package_ids
    ]
    if len(matches) > 1:
        raise ValueError(f"multiple unified CLI routes claim {package_id}")
    return matches[0] if matches else None
