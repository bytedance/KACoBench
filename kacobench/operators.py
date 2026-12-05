# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kacobench.operators — the PURE-DECLARATION operator registry.

ONE place that declares, per ``runner``, the answer-free metadata:

  * input_keys        — the ``case_input`` dict keys
  * card_body         — the ``## Operation`` card math
  * public_param_keys — the per-operator slice of the spec/submission public param allow-list
  * generator         — the generator name that builds this runner's L1/L2 input
  * activation_keys   — the runtime fields refreshed between official calls, indexed by generator
  * route_task        — for L3 runners, the ``parameters.model_config.task`` discriminator;
                        None for L1/L2
  * l3_family         — the L3 eval-spec family name (e.g. lm/ssm/
                        frozen_text_generation); None for L1/L2

STRICTLY ANSWER-FREE + dep-light: this module imports ONLY stdlib. It carries NO oracle / builder /
eval callables and NEVER imports torch, the evaluation layer, or harness — so answer-side code
(kacobench.dispatch, kacobench.evaluation.grading.run_case) and answer-FREE code (scripts.workspace.spec_projection,
kacobench.case_spec, scripts.workspace.self_check) can both import it without a cycle and without a solver-facing
module ever touching the oracle. The real oracle / builder / eval functions are bound SEPARATELY in the
trusted runtime layer (kacobench.evaluation.l2.operator_bindings) keyed by the same ``runner`` strings.

A runner's LEVEL and FAMILY are CASE attributes, not operator attributes, so there is no
``level``/``family`` field here.

DISCOVER-POLICY anti-cheat keys (b_structure / input_spectrum / gram_structure / sigma_max / …) are
DELIBERATELY absent from every ``public_param_keys`` — they must be discovered from the real operator
tensors, never published. Absence == hidden, by construction (fail-closed).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


# --------------------------------------------------------------------------- #
# card_body helpers (operation-branched) — pure string functions, no torch     #
# --------------------------------------------------------------------------- #
def _conv_math(operation: str | None) -> str:
    return (
        "Strided channel-GLU convolution:\n\n"
        "    V, G = conv1d(X, W_2C, bias, stride=s, padding=p).chunk(2, dim=1)\n"
        "    Y = V * sigmoid(G)\n"
    )


def _attention_math(operation: str | None) -> str:
    forward = (
        "Scaled dot-product attention (the reference uses the fused SDPA kernel;\n"
        "math equivalent to the explicit form below):\n\n"
        "    scores = (Q @ K.T) / sqrt(head_dim) + mask\n"
        "    A      = softmax(scores)\n"
        "    out    = A @ V\n\n"
        "Causal decoder attention: a prefill (q_len > 1) uses a lower-triangular\n"
        "mask; the decode step (q_len == 1) attends to the whole KV cache (no mask).\n"
        "Grouped-query attention broadcasts the kv heads to the query heads.\n"
    )
    return forward


def _frozen_positionwise_input_keys(operation: str | None) -> dict[str, str]:
    if operation in {"gelu_feed_forward", "relu_feed_forward"}:
        return {
            "x": "tensor",
            "in_weight": "tensor",
            "in_bias": "tensor",
            "out_weight": "tensor",
            "out_bias": "tensor",
            "activation_variant": "str",
            "operation": "str",
        }
    if operation == "swiglu_feed_forward_separate_gate_up":
        return {
            "x": "tensor",
            "gate_weight": "tensor",
            "up_weight": "tensor",
            "out_weight": "tensor",
            "operation": "str",
        }
    if operation == "swiglu_feed_forward_fused_biased":
        return {
            "x": "tensor",
            "fused_weight": "tensor",
            "fused_bias": "tensor",
            "out_weight": "tensor",
            "out_bias": "tensor",
            "operation": "str",
        }
    raise ValueError(f"unknown frozen positionwise operation: {operation!r}")


def _frozen_positionwise_card(operation: str | None) -> str:
    if operation == "swiglu_feed_forward_separate_gate_up":
        return "Bias-free separate gate/up projections, SiLU gating, and a bias-free down projection."
    if operation == "swiglu_feed_forward_fused_biased":
        return "One fused biased two-branch projection, SiLU gating, and a biased output projection."
    return (
        "A pure two-projection positionwise feed-forward update with bias-aware affine "
        "layers. The operation selects exact/gelu_new GELU or ReLU. Normalization and "
        "residual addition are outside this architecture-module boundary."
    )


def _frozen_qwen18_decoder_input_keys(operation: str | None) -> dict[str, str]:
    keys = {
        k: "tensor"
        for k in (
            "hidden",
            "norm1_weight",
            "packed_qkv_weight",
            "packed_qkv_bias",
            "attention_out_weight",
            "norm2_weight",
            "w1_weight",
            "w2_weight",
            "ffn_out_weight",
            "rope_cos",
            "rope_sin",
        )
    } | {
        "heads": "int",
        "attention_scale": "float",
        "norm_eps": "float",
        "operation": "str",
    }
    if operation == "qwen18_decoder_layer_decode_cache_update":
        keys.update({"prior_k": "tensor", "prior_v": "tensor"})
    elif operation != "qwen18_decoder_layer_prefill":
        raise ValueError(f"unknown Qwen decoder-layer operation: {operation!r}")
    return keys


_CROSS_ATTENTION_DECODER_HANDOFF_BODY = (
    "Real-model-derived decoder cross-attention plus feed-forward update, scored without the "
    "unchanged decoder residual identity. Apply biased LayerNorm and a biased Q projection; attend "
    "with the explicit checkpoint scale over initialized, read-only encoder K/V state. Project the "
    "attended value through biased O and add it to the decoder state. A second biased LayerNorm and "
    "biased ReLU feed-forward path produce the final update. All tensors and arithmetic use FP32; "
    "dropout is disabled and encoder K/V initialization is outside the timed boundary.\n"
)


_SHARED_EXPERT_MOE_HANDOFF_BODY = (
    "Top-k routed SwiGLU experts plus an always-on packed shared SwiGLU branch:\n\n"
    "    scores = softmax(x @ router.T + router_bias)\n"
    "    w,idx  = topk(scores,k)\n"
    "    R      = sum_{e in idx} w_e * SwiGLU_e(x)\n"
    "    S      = sigmoid(x @ shared_expert_gate.T) * SwiGLU_shared(x)\n"
    "    return R + S\n\n"
    "The `normalize_topk_prob` and `use_shared_expert_gate` inputs define whether selected router "
    "weights are renormalized and whether the learned sigmoid shared-expert gate is applied. Expert "
    "weights use the supplied packed representation. The return excludes the enclosing residual; "
    "both routed and shared branches contribute.\n"
)


# --------------------------------------------------------------------------- #
# input_keys helper (operation-dependent conv)                                 #
# --------------------------------------------------------------------------- #
_CONV_BASE_KEYS: dict[str, str] = {
    "x": "tensor",
    "weight": "tensor",
    "groups": "int",
    "operation": "str",
    "padding": "int",
}
_CONV_STRIDED_GLU_KEYS: dict[str, str] = {"bias": "tensor", "stride": "int"}


def _conv_input_keys(operation: str | None) -> dict[str, str]:
    """convolution_reference's input keys (the strided channel-GLU operation)."""
    return dict(_CONV_BASE_KEYS) | _CONV_STRIDED_GLU_KEYS


# --------------------------------------------------------------------------- #
# per-operator public param slices                                             #
# --------------------------------------------------------------------------- #
# Shape / structural / numeric-regime keys shared by MANY operators — added to every operator's public
# set; a new operator declares only its own keys.
_COMMON_PARAM_KEYS: tuple[str, ...] = (
    "m",
    "n",
    "k",
    "batch_size",
    "panel_batch_size",
    "broadcast_a",
    "broadcast_b",
    "channels",
    "seq_len",
    "kernel_size",
    "in_features",
    "out_features",
    "rows",
    "cols",
    "rank",
    "out_channels",
    "height",
    "width",
    "depth",
    "num_experts",
    "num_tokens",
    "top_k",
    "hidden_size",
    "intermediate_size",
    "state_size",
    "chunk_size",
    "stride",
    "predictor_hidden_size",
    "duration_kernel_size",
    "predictor_uses_padding_mask",
    "bn_eps",
    "normalize_topk_prob",
    "routed_scaling_factor",
    "heads",
    "kv_heads",
    "q_len",
    "kv_len",
    "head_dim",
    "hidden_features",
    "operation",
    "spectrum",
    "b_layout",
    "input_structure",
    "activation",
    "gated",
    "training_forward",
    "block_layout",
    "phase",
    "phase_protocol",
    "state_adapter",
    "momentum",
    "dropout_p",
    "lr",
    "weight_decay",
    "num_groups",
)

# Production runners with a non-Torch worker ABI are intentionally not entries
# in ``_SPECS``: adding them there would make the ordinary L3 builder registry
# claim ownership of an external runtime.  They still need an explicit public
# parameter boundary for ``submission_meta``.  Keep that small declaration
# here, in the same dependency-free module, so an external runner never falls
# back to the all-operator union.
_EXTERNAL_PUBLIC_PARAM_KEYS: dict[str, tuple[str, ...]] = {
    "octo_action_fidelity_reference": (),
}

_EXTERNAL_INPUT_KEYS: dict[str, dict[str, str]] = {
    "octo_action_fidelity_reference": {
        "module": "OctoModel",
        "observation": "dict",
        "task": "dict",
        "seed": "int",
        "argmax": "bool",
    },
}


def _frozen_pairwise_input_keys(operation: str | None) -> dict[str, str]:
    if operation == "graph_structural_attention_bias":
        return {
            "shortest_path": "tensor",
            "edge_input": "tensor",
            "distance_table": "tensor",
            "edge_table": "tensor",
            "edge_distance_transform": "tensor",
            "graph_token_bias": "tensor",
            "heads": "int",
            "operation": "str",
        }
    if operation == "bidirectional_self_attention":
        return {
            "q": "tensor",
            "k": "tensor",
            "v": "tensor",
            "additive_bias": "tensor",
            "heads": "int",
            "operation": "str",
        }
    if operation == "decomposed_2d_relative_position_attention":
        return {
            k: "tensor"
            for k in (
                "hidden",
                "qkv_weight",
                "qkv_bias",
                "out_weight",
                "out_bias",
                "rel_height",
                "rel_width",
            )
        } | {
            "height": "int",
            "width": "int",
            "window_size": "int",
            "heads": "int",
            "operation": "str",
        }
    if operation == "latent_query_cross_attention_resampler":
        return {
            k: "tensor"
            for k in (
                "vision_tokens",
                "latent_queries",
                "q_weight",
                "q_bias",
                "k_weight",
                "k_bias",
                "v_weight",
                "v_bias",
                "out_weight",
                "out_bias",
            )
        } | {"heads": "int", "visibility_policy": "str", "operation": "str"}
    if operation in {
        "projected_innernorm_causal_mha_prefill",
        "projected_innernorm_causal_mha_decode",
    }:
        return {
            k: "tensor"
            for k in (
                "hidden",
                "q_weight",
                "q_bias",
                "k_weight",
                "k_bias",
                "v_weight",
                "v_bias",
                "inner_norm_weight",
                "inner_norm_bias",
                "out_weight",
                "out_bias",
                "prior_k",
                "prior_v",
            )
        } | {"heads": "int", "norm_eps": "float", "operation": "str"}
    if operation == "group_structured_causal_attention":
        return {
            "q": "tensor",
            "k": "tensor",
            "v": "tensor",
            "additive_bias": "tensor",
            "operation": "str",
        }
    if operation == "prenorm_projected_cross_attention":
        return {
            "decoder_hidden": "tensor",
            "encoder_hidden": "tensor",
            "norm_weight": "tensor",
            "norm_bias": "tensor",
            "q_weight": "tensor",
            "q_bias": "tensor",
            "k_weight": "tensor",
            "k_bias": "tensor",
            "v_weight": "tensor",
            "v_bias": "tensor",
            "o_weight": "tensor",
            "o_bias": "tensor",
            "heads": "int",
            "attention_scale": "float",
            "norm_eps": "float",
            "operation": "str",
        }
    if operation == "cross_attention_fixed_kv_reuse":
        return {
            "decoder_hidden": "tensor",
            "norm_weight": "tensor",
            "norm_bias": "tensor",
            "q_weight": "tensor",
            "q_bias": "tensor",
            "o_weight": "tensor",
            "o_bias": "tensor",
            "encoder_k": "tensor",
            "encoder_v": "tensor",
            "heads": "int",
            "attention_scale": "float",
            "norm_eps": "float",
            "operation": "str",
        }
    if operation == "bidirectional_mha":
        return {
            "hidden": "tensor",
            "q_weight": "tensor",
            "q_bias": "tensor",
            "k_weight": "tensor",
            "k_bias": "tensor",
            "v_weight": "tensor",
            "v_bias": "tensor",
            "out_weight": "tensor",
            "out_bias": "tensor",
            "additive_bias": "tensor",
            "heads": "int",
            "operation": "str",
        }
    if operation == "prenorm_bidirectional_mha_layerscale":
        keys = {
            "hidden": "tensor",
            "norm_weight": "tensor",
            "qkv_weight": "tensor",
            "qkv_bias": "tensor",
            "out_weight": "tensor",
            "out_bias": "tensor",
            "branch_scale": "tensor",
            "additive_bias": "tensor",
            "heads": "int",
            "norm_eps": "float",
            "operation": "str",
        }
        keys["norm_bias"] = "tensor"
        return keys
    if operation in {
        "prenorm_bidirectional_mha_separate_qkv_all_bias",
        "prenorm_bidirectional_mha_separate_qkv_key_bias_free",
    }:
        keys = {
            "hidden": "tensor",
            "norm_weight": "tensor",
            "norm_bias": "tensor",
            "q_weight": "tensor",
            "q_bias": "tensor",
            "k_weight": "tensor",
            "v_weight": "tensor",
            "v_bias": "tensor",
            "out_weight": "tensor",
            "out_bias": "tensor",
            "additive_bias": "tensor",
            "heads": "int",
            "norm_eps": "float",
            "operation": "str",
        }
        if operation.endswith("all_bias"):
            keys["k_bias"] = "tensor"
        return keys
    if operation in {
        "prenorm_bidirectional_mha_fused_qkv_bias_aware",
        "prenorm_bidirectional_mha_fused_qkv_bias_free",
    }:
        keys = {
            "hidden": "tensor",
            "norm_weight": "tensor",
            "norm_bias": "tensor",
            "qkv_weight": "tensor",
            "out_weight": "tensor",
            "additive_bias": "tensor",
            "heads": "int",
            "norm_eps": "float",
            "operation": "str",
        }
        if operation.endswith("bias_aware"):
            keys.update({"qkv_bias": "tensor", "out_bias": "tensor"})
        return keys
    if operation == "packed_qkv_projected_mha_prefill":
        return {
            "hidden": "tensor",
            "norm_weight": "tensor",
            "norm_bias": "tensor",
            "packed_qkv_weight": "tensor",
            "packed_qkv_bias": "tensor",
            "out_weight": "tensor",
            "out_bias": "tensor",
            "heads": "int",
            "attention_scale": "float",
            "norm_eps": "float",
            "operation": "str",
        }
    if operation in {
        "projected_mha_prefill",
        "projected_mha_decode_cache_update",
        "projected_mha_decode_cache_update_key_bias_free",
    }:
        keys = {
            "hidden": "tensor",
            "norm_weight": "tensor",
            "norm_bias": "tensor",
            "q_weight": "tensor",
            "q_bias": "tensor",
            "k_weight": "tensor",
            "k_bias": "tensor",
            "v_weight": "tensor",
            "v_bias": "tensor",
            "o_weight": "tensor",
            "o_bias": "tensor",
            "heads": "int",
            "kv_heads": "int",
            "attention_scale": "float",
            "norm_eps": "float",
            "operation": "str",
        }
        if operation in {
            "projected_mha_decode_cache_update",
            "projected_mha_decode_cache_update_key_bias_free",
        }:
            keys.update({"prior_k": "tensor", "prior_v": "tensor"})
        if operation.endswith("key_bias_free"):
            keys.pop("k_bias")
        return keys
    if operation in {
        "output_gated_projected_gqa_prefill",
        "output_gated_projected_gqa_decode",
    }:
        keys = {
            "hidden": "tensor",
            "norm_weight": "tensor",
            "q_weight": "tensor",
            "k_weight": "tensor",
            "v_weight": "tensor",
            "o_weight": "tensor",
            "q_norm_weight": "tensor",
            "k_norm_weight": "tensor",
            "output_gate_weight": "tensor",
            "rope_cos": "tensor",
            "rope_sin": "tensor",
            "heads": "int",
            "kv_heads": "int",
            "attention_scale": "float",
            "norm_eps": "float",
            "operation": "str",
        }
        if operation.endswith("_decode"):
            keys.update({"prior_k": "tensor", "prior_v": "tensor"})
        return keys
    if operation in {"projected_nope_gqa_prefill", "projected_nope_gqa_decode"}:
        keys = {
            "hidden": "tensor",
            "norm_weight": "tensor",
            "q_weight": "tensor",
            "k_weight": "tensor",
            "v_weight": "tensor",
            "o_weight": "tensor",
            "heads": "int",
            "kv_heads": "int",
            "attention_scale": "float",
            "norm_eps": "float",
            "operation": "str",
        }
        if operation.endswith("_decode"):
            keys.update({"prior_k": "tensor", "prior_v": "tensor"})
        return keys
    if operation in {
        "projected_rope_separate_qkv_prefill",
        "projected_rope_separate_qkv_decode_cache_update",
    }:
        keys = {
            "hidden": "tensor",
            "norm_weight": "tensor",
            "q_weight": "tensor",
            "k_weight": "tensor",
            "v_weight": "tensor",
            "o_weight": "tensor",
            "rope_cos": "tensor",
            "rope_sin": "tensor",
            "heads": "int",
            "kv_heads": "int",
            "attention_scale": "float",
            "norm_eps": "float",
            "operation": "str",
        }
        if operation.endswith("decode_cache_update"):
            keys.update({"prior_k": "tensor", "prior_v": "tensor"})
        return keys
    if operation in {
        "projected_rope_packed_qkv_prefill",
        "projected_rope_packed_qkv_decode_cache_update",
    }:
        keys = {
            "hidden": "tensor",
            "norm_weight": "tensor",
            "packed_qkv_weight": "tensor",
            "packed_qkv_bias": "tensor",
            "o_weight": "tensor",
            "rope_cos": "tensor",
            "rope_sin": "tensor",
            "heads": "int",
            "kv_heads": "int",
            "attention_scale": "float",
            "norm_eps": "float",
            "operation": "str",
        }
        if operation.endswith("decode_cache_update"):
            keys.update({"prior_k": "tensor", "prior_v": "tensor"})
        return keys
    if operation in {"projected_qknorm_gqa_prefill", "projected_qknorm_gqa_decode"}:
        keys = {
            "hidden": "tensor",
            "q_weight": "tensor",
            "k_weight": "tensor",
            "v_weight": "tensor",
            "o_weight": "tensor",
            "q_norm_weight": "tensor",
            "k_norm_weight": "tensor",
            "branch_norm_weight": "tensor",
            "rope_cos": "tensor",
            "rope_sin": "tensor",
            "heads": "int",
            "kv_heads": "int",
            "attention_scale": "float",
            "norm_eps": "float",
            "operation": "str",
        }
        if operation.endswith("_decode"):
            keys.update({"prior_k": "tensor", "prior_v": "tensor"})
        return keys
    raise ValueError(f"unknown frozen pairwise operation: {operation!r}")


def _frozen_pairwise_card(operation: str | None) -> str:
    bodies = {
        "graph_structural_attention_bias": (
            "Construct a per-head additive attention bias from all-pairs shortest-path distance, "
            "the complete edge sequence on a deterministic shortest path with hop-specific transforms, and graph-token metadata. "
            "Degree centrality belongs to GraphNodeFeature handoff, not this timed module."
        ),
        "bidirectional_self_attention": (
            "Prepared-QKV full bidirectional attention: softmax(QK^T/sqrt(D) + additive_bias)V. "
            "Projection, normalization, residual, and feed-forward computation are outside this core."
        ),
        "decomposed_2d_relative_position_attention": "Global or pad/partition/reverse windowed projected 2D attention whose score contains query-dependent decomposed height and width relative-position terms before softmax.",
        "latent_query_cross_attention_resampler": "Normalize learned latent queries and K/V formed by concatenating vision tokens with those latents; cross-attend to a fixed-length latent output.",
        "projected_innernorm_causal_mha_prefill": "Projected causal MHA with LayerNorm between merged attention context and output projection; return the pre-residual update.",
        "projected_innernorm_causal_mha_decode": "Stateful single-token counterpart of inner-normalized causal MHA; append K/V and return branch update plus cache.",
        "group_structured_causal_attention": (
            "Prepared-QKV attention over an explicit block/grid visibility pattern. This is the "
            "attention core only and contains no MLP."
        ),
        "prenorm_projected_cross_attention": (
            "Biased LayerNorm decoder hidden states, use biased Q/K/V projections and explicit "
            "query scaling for full cross attention, then apply a biased output projection. "
            "Return the branch update before residual add."
        ),
        "cross_attention_fixed_kv_reuse": "Apply biased decoder pre-norm and biased query projection with explicit source query scaling, attend to fixed prepared encoder K/V reused across decode steps, and apply the biased output projection; encoder K/V are read-only rather than a growing self cache.",
        "bidirectional_mha": "Project hidden states to Q/K/V, perform full bidirectional attention, and output-project; return the branch update before residual add.",
        "prenorm_bidirectional_mha_layerscale": "LayerNorm hidden states, project Q/K/V, perform full bidirectional attention, output-project, and apply a learned per-channel LayerScale before residual add.",
        "prenorm_bidirectional_mha_separate_qkv_all_bias": "Biased pre-LayerNorm, separate biased Q/K/V, full mask-aware bidirectional attention, and biased output projection before residual add.",
        "prenorm_bidirectional_mha_separate_qkv_key_bias_free": "Biased pre-LayerNorm, separate Q/V-biased and K-bias-free projections, full mask-aware bidirectional attention, and biased output projection before residual add.",
        "prenorm_bidirectional_mha_fused_qkv_bias_aware": "Biased pre-LayerNorm, one fused biased QKV projection, full mask-aware bidirectional attention, and biased output projection before residual add.",
        "prenorm_bidirectional_mha_fused_qkv_bias_free": "Biased pre-LayerNorm, one fused bias-free QKV projection, full mask-aware bidirectional attention, and bias-free output projection before residual add.",
        "projected_mha_prefill": "LayerNorm plus bias-aware projected causal MHA prefill module; return the branch update before residual add.",
        "packed_qkv_projected_mha_prefill": "LayerNorm plus one checkpoint-native packed biased QKV projection, causal MHA and biased output projection; tensors retain GPT-style Conv1D [in,out] layout and the result is before residual add.",
        "projected_mha_decode_cache_update": "Single-token projected causal MHA that appends current K/V to the prior cache and returns both branch update and updated cache.",
        "projected_mha_decode_cache_update_key_bias_free": "Single-token projected causal MHA with Q/V-biased but K-bias-free projections; appends current K/V and returns branch update plus updated cache.",
        "projected_rope_separate_qkv_prefill": "Bias-free separate-QKV RMSNorm/RoPE causal attention prefill; GQA versus MHA is an explicit head-geometry input contract.",
        "projected_rope_separate_qkv_decode_cache_update": "Stateful single-token counterpart of bias-free separate-QKV RMSNorm/RoPE attention; appends and returns K/V state.",
        "projected_rope_packed_qkv_prefill": "RMSNorm, one packed biased QKV projection, FP32 full-width split-half RoPE with restoration to the projected Q/K dtype, causal MHA and bias-free output projection before residual add.",
        "projected_rope_packed_qkv_decode_cache_update": "Stateful single-token counterpart of the packed biased-QKV module with FP32 full-width split-half RoPE; appends and returns K/V state.",
        "output_gated_projected_gqa_prefill": "Projected RoPE GQA prefill with an input-dependent sigmoid output gate before output projection.",
        "output_gated_projected_gqa_decode": "Stateful single-token counterpart of output-gated projected RoPE GQA; returns updated KV cache.",
        "projected_nope_gqa_prefill": "Projected causal GQA prefill with no positional transform and an explicit attention scale.",
        "projected_nope_gqa_decode": "Stateful single-token NoPE GQA; returns updated KV cache.",
        "projected_qknorm_gqa_prefill": "Raw hidden states through bias-free projected RoPE GQA with per-head Q/K normalization and post-output branch RMSNorm; no input normalization.",
        "projected_qknorm_gqa_decode": "Stateful single-token counterpart of the raw-input Q/K-normalized projected GQA branch; appends and returns the updated KV cache.",
    }
    return bodies.get(operation, "")


def _frozen_state_input_keys(operation: str | None) -> dict[str, str]:
    if operation == "matrix_state_update":
        return {
            k: "tensor" for k in ("q", "k", "v", "decay", "beta", "initial_state")
        } | {"operation": "str"}
    if operation == "channelwise_state_scan":
        return {
            k: "tensor"
            for k in (
                "x",
                "dt",
                "b",
                "c",
                "z",
                "a",
                "d_skip",
                "dt_bias",
                "initial_state",
            )
        } | {"operation": "str"}
    if operation == "headwise_state_scan":
        return {
            k: "tensor"
            for k in ("x", "dt", "b", "c", "a", "d_skip", "dt_bias", "initial_state")
        } | {"num_groups": "int", "chunk_size": "int", "operation": "str"}
    if operation in {"gated_delta_mixer_prefill", "gated_delta_mixer_decode"}:
        keys = {
            k: "tensor"
            for k in (
                "hidden",
                "norm_weight",
                "qkv_weight",
                "z_weight",
                "beta_weight",
                "decay_weight",
                "conv_weight",
                "dt_bias",
                "a_log",
                "gated_norm_weight",
                "out_weight",
            )
        }
        if operation.endswith("_decode"):
            keys.update({"conv_state": "tensor", "recurrent_state": "tensor"})
        return keys | {
            "key_heads": "int",
            "value_heads": "int",
            "key_head_dim": "int",
            "value_head_dim": "int",
            "norm_eps": "float",
            "operation": "str",
        }
    if operation == "mamba1_mixer_prefill":
        keys = {
            k: "tensor"
            for k in (
                "hidden",
                "norm_weight",
                "in_weight",
                "x_proj_weight",
                "dt_proj_weight",
                "dt_bias",
                "conv_weight",
                "conv_bias",
                "out_weight",
                "a",
                "d_skip",
            )
        }
        return keys | {"norm_eps": "float", "operation": "str"}
    if operation in {"mamba2_mixer_prefill", "mamba2_mixer_decode"}:
        keys = {
            k: "tensor"
            for k in (
                "hidden",
                "norm_weight",
                "in_weight",
                "conv_weight",
                "conv_bias",
                "out_weight",
                "a",
                "d_skip",
                "dt_bias",
                "post_gate_norm",
            )
        }
        if operation.endswith("_decode"):
            keys.update({"conv_state": "tensor", "recurrent_state": "tensor"})
        return keys | {
            "heads": "int",
            "head_dim": "int",
            "state_size": "int",
            "num_groups": "int",
            "kernel_size": "int",
            "chunk_size": "int",
            "norm_eps": "float",
            "operation": "str",
        }
    raise ValueError(f"unknown frozen persistent-state operation: {operation!r}")


def _frozen_state_card(operation: str | None) -> str:
    if operation == "matrix_state_update":
        return "Gated DeltaNet matrix-memory recurrence with decay and prediction-error rank-one updates; returns sequence output and final matrix state."
    if operation == "channelwise_state_scan":
        return "Mamba-1 per-channel selective SSM with input-dependent dt/B/C, fixed A and D skip, z gate; returns output and final recurrent state."
    if operation == "headwise_state_scan":
        return "Mamba-2/SSD recurrence with state organized by head and head-dimension, grouped B/C and chunk geometry; returns output and final state."
    if operation and operation.endswith("_prefill"):
        return "Projected persistent-state mixer over a full sequence, including input norm, causal depthwise convolution, recurrence/gating and output projection; excludes residual add and returns final states."
    if operation and operation.endswith("_decode"):
        return "Single-token projected persistent-state mixer that reads and updates explicit convolution and recurrent state; excludes residual add and returns updated states."
    return ""


def _frozen_structural_input_keys(operation: str | None) -> dict[str, str]:
    if operation == "gelu_feed_forward_with_layernorm":
        return {
            k: "tensor"
            for k in (
                "x",
                "in_weight",
                "in_bias",
                "inner_norm_weight",
                "inner_norm_bias",
                "out_weight",
                "out_bias",
            )
        } | {"norm_eps": "float", "operation": "str"}
    if operation == "split_transform_merge_block":
        prefixes = ("main", "bypass", "bottleneck_in", "bottleneck_out", "merge")
        keys = {
            k: "tensor"
            for k in (
                "lateral",
                "main_weight",
                "bypass_weight",
                "bottleneck_in",
                "bottleneck_out",
                "merge_weight",
            )
        }
        keys.update(
            {
                f"{prefix}_bn_{suffix}": "tensor"
                for prefix in prefixes
                for suffix in ("weight", "bias", "mean", "var")
            }
        )
        return keys | {
            "bottleneck_count": "int",
            "bottleneck_shortcut": "bool",
            "bn_eps": "float",
            "operation": "str",
        }
    if operation == "upsample_concat_fusion":
        prefixes = (
            "upper_projection",
            "main",
            "bypass",
            "bottleneck_in",
            "bottleneck_out",
            "merge",
        )
        keys = {
            k: "tensor"
            for k in (
                "lateral",
                "upper",
                "upper_projection",
                "main_weight",
                "bypass_weight",
                "bottleneck_in",
                "bottleneck_out",
                "merge_weight",
            )
        }
        keys.update(
            {
                f"{prefix}_bn_{suffix}": "tensor"
                for prefix in prefixes
                for suffix in ("weight", "bias", "mean", "var")
            }
        )
        return keys | {
            "bottleneck_count": "int",
            "bottleneck_shortcut": "bool",
            "bn_eps": "float",
            "operation": "str",
        }
    if operation == "strided_attention_adapter":
        return {
            k: "tensor"
            for k in (
                "x",
                "padding_mask",
                "residual_conv",
                "residual_conv_bias",
                "attention_conv",
                "attention_conv_bias",
                "qkv_weight",
                "qkv_bias",
                "attn_out",
                "attn_out_bias",
                "ff_in",
                "ff_in_bias",
                "ff_out",
                "ff_out_bias",
                "norm_weights",
                "norm_biases",
            )
        } | {
            "heads": "int",
            "kernel_size": "int",
            "stride": "int",
            "norm_eps": "float",
            "operation": "str",
        }
    if operation == "duration_sequence_expansion":
        return {
            k: "tensor"
            for k in (
                "x",
                "padding_mask",
                "duration_conv1_weight",
                "duration_conv1_bias",
                "duration_norm1_weight",
                "duration_norm1_bias",
                "duration_conv2_weight",
                "duration_conv2_bias",
                "duration_norm2_weight",
                "duration_norm2_bias",
                "duration_weight",
                "duration_bias",
            )
        } | {
            "duration_kernel_size": "int",
            "norm_eps": "float",
            "predictor_uses_padding_mask": "bool",
            "padding_policy": "str",
            "operation": "str",
        }
    if operation == "pyramid_pooling_fusion":
        return {
            k: "tensor"
            for k in (
                "x",
                "pool_weights",
                "fusion_weight",
                "pool_bn_weight",
                "pool_bn_bias",
                "pool_bn_mean",
                "pool_bn_var",
                "fusion_bn_weight",
                "fusion_bn_bias",
                "fusion_bn_mean",
                "fusion_bn_var",
            )
        } | {"bn_eps": "float", "levels": "tuple", "operation": "str"}
    if operation == "spatial_2x2_token_downsample_projector":
        return {
            k: "tensor"
            for k in (
                "tokens",
                "norm_weight",
                "norm_bias",
                "in_weight",
                "in_bias",
                "out_weight",
                "out_bias",
            )
        } | {"height": "int", "width": "int", "norm_eps": "float", "operation": "str"}
    if operation == "two_stage_stride2_feature_compression":
        return {k: "tensor" for k in ("x", "first_weight", "second_weight")} | {
            "operation": "str"
        }
    if operation == "weight_standardized_conv_groupnorm_relu":
        return {
            k: "tensor"
            for k in (
                "x",
                "raw_weight",
                "conv_bias",
                "groupnorm_weight",
                "groupnorm_bias",
            )
        } | {
            "groups": "int",
            "stride": "int",
            "standardize_eps": "float",
            "standardize_formula": "str",
            "norm_eps": "float",
            "operation": "str",
        }
    if operation == "projected_deformable_sampling_module":
        return {
            "x": "tensor",
            "depthwise_weight": "tensor",
            "depthwise_bias": "tensor",
            "offset_weight": "tensor",
            "offset_bias": "tensor",
            "mask_weight": "tensor",
            "mask_bias": "tensor",
            "branch_norm_weight": "tensor",
            "branch_norm_bias": "tensor",
            "value_weight": "tensor",
            "value_bias": "tensor",
            "out_weight": "tensor",
            "out_bias": "tensor",
            "points": "int",
            "kernel_size": "int",
            "stride": "int",
            "padding": "int",
            "dilation": "int",
            "offset_scale": "float",
            "norm_eps": "float",
            "operation": "str",
        }
    if operation == "periodic_neighbor_triplet_topology_construction":
        return {
            "cart_coords": "tensor",
            "lattice": "tensor",
            "num_atoms": "tensor",
            "cutoff": "float",
            "max_neighbors": "int",
            "max_cell_images_per_dim": "int",
            "operation": "str",
        }
    if operation == "radial_edge_modulated_neighbor_sum":
        return {
            "edge_messages": "tensor",
            "radial_features": "tensor",
            "target_index": "tensor",
            "num_nodes": "tensor",
            "radial_projection_weight": "tensor",
            "sum_scale_factor": "tensor",
            "operation": "str",
        }
    if operation == "triplet_basis_conditioned_edge_interaction":
        return {
            key: "tensor"
            for key in (
                "edge_messages",
                "radial_basis",
                "circular_rbf",
                "circular_sph",
                "triplet_ragged_index",
                "symmetric_swap_index",
                "triplet_input_edge",
                "triplet_output_edge",
                "dense_ba_weight",
                "radial_projection_weight",
                "down_projection_weight",
                "bilinear_weight",
                "up_ca_weight",
                "up_ac_weight",
                "radial_scale_factor",
                "circular_scale_factor",
            )
        } | {
            "scaled_silu_factor": "float",
            "merge_scale_factor": "float",
            "operation": "str",
        }
    if operation == "time_conditioned_residual_conv":
        return {
            k: "tensor"
            for k in (
                "x",
                "condition",
                "norm1_weight",
                "norm1_bias",
                "norm2_weight",
                "norm2_bias",
                "conv1_weight",
                "conv1_bias",
                "conv2_weight",
                "conv2_bias",
                "condition_weight",
                "condition_bias",
                "skip_weight",
                "skip_bias",
            )
        } | {
            "groups": "int",
            "norm_eps": "float",
            "skip_policy": "str",
            "output_scale_factor": "float",
            "operation": "str",
        }
    if operation == "multiscale_skip_feature_fusion":
        return {
            k: "tensor"
            for k in (
                "decoder_feature",
                "encoder_skip",
                "condition",
                "norm1_weight",
                "norm1_bias",
                "norm2_weight",
                "norm2_bias",
                "conv1_weight",
                "conv1_bias",
                "conv2_weight",
                "conv2_bias",
                "skip_weight",
                "skip_bias",
                "condition_weight",
                "condition_bias",
            )
        } | {
            "groups": "int",
            "norm_eps": "float",
            "skip_policy": "str",
            "output_scale_factor": "float",
            "operation": "str",
        }
    if operation == "temporal_pack_projector":
        return {
            "x": "tensor",
            "in_weight": "tensor",
            "out_weight": "tensor",
            "pack_size": "int",
            "operation": "str",
        }
    if operation == "ffn_attention_conv_ffn_block":
        return {
            k: "tensor"
            for k in (
                "x",
                "norm_weights",
                "norm_biases",
                "ff1_in",
                "ff1_in_bias",
                "ff1_out",
                "ff1_out_bias",
                "qkv_weight",
                "qkv_bias",
                "attn_out",
                "attn_out_bias",
                "conv_in",
                "depthwise_weight",
                "conv_out",
                "conv_norm_weight",
                "conv_norm_bias",
                "ff2_in",
                "ff2_in_bias",
                "ff2_out",
                "ff2_out_bias",
                "relative_key",
                "padding_mask",
            )
        } | {
            "relative_left": "int",
            "relative_right": "int",
            "heads": "int",
            "norm_eps": "float",
            "operation": "str",
        }
    if operation in {
        "postnorm_gelu_encoder_layer_separate_qkv_all_bias",
        "prenorm_gelu_encoder_layer_separate_qkv_all_bias",
        "prenorm_gelu_encoder_layer_separate_qkv_key_bias_free",
        "prenorm_gelu_encoder_layer_fused_qkv_bias_aware",
        "prenorm_gelu_encoder_layer_fused_qkv_bias_free",
    }:
        keys = {
            k: "tensor"
            for k in (
                "x",
                "norm_weights",
                "norm_biases",
                "attn_out",
                "ff_in",
                "ff_in_bias",
                "ff_out",
                "ff_out_bias",
                "additive_bias",
            )
        } | {"heads": "int", "norm_eps": "float", "operation": "str"}
        if "separate_qkv" in operation:
            keys.update(
                {
                    k: "tensor"
                    for k in (
                        "q_weight",
                        "q_bias",
                        "k_weight",
                        "v_weight",
                        "v_bias",
                        "attn_out_bias",
                    )
                }
            )
            if operation.endswith("all_bias"):
                keys["k_bias"] = "tensor"
        else:
            keys["qkv_weight"] = "tensor"
            if operation.endswith("bias_aware"):
                keys.update({"qkv_bias": "tensor", "attn_out_bias": "tensor"})
        return keys
    if operation == "layerscale_swiglu_encoder_block":
        keys = {
            k: "tensor"
            for k in (
                "x",
                "norm_weights",
                "qkv_weight",
                "attn_out",
                "ff_in",
                "ff_out",
                "branch_scales",
            )
        } | {"heads": "int", "norm_eps": "float", "operation": "str"}
        keys.update(
            {
                name: "tensor"
                for name in (
                    "norm_biases",
                    "qkv_bias",
                    "attn_out_bias",
                    "ff_in_bias",
                    "ff_out_bias",
                )
            }
        )
        return keys
    raise ValueError(f"unknown frozen structural operation: {operation!r}")


def _frozen_structural_card(operation: str | None) -> str:
    bodies = {
        "gelu_feed_forward_with_layernorm": "Bias-aware Linear, GELU, intermediate LayerNorm, and output Linear; outer norm and residual are excluded.",
        "split_transform_merge_block": "Split a feature map into transformed and bypass branches, retaining explicit inference Conv-BN-SiLU modules, then residual-bottleneck, concatenate and merge.",
        "upsample_concat_fusion": "Project and upsample an upper pyramid feature, concatenate a lateral feature, then run explicit inference Conv-BN-SiLU CSP fusion.",
        "strided_attention_adapter": "Two distinct kernel-8/stride-8 Conv-GLU branches preserve residual and attention inputs, synchronously update the padding mask, then run bidirectional attention and ReLU FFN; the mask is scored.",
        "duration_sequence_expansion": "Run two Conv-ReLU-LayerNorm predictor stages and a scalar projection, derive integer durations, and score both value-dependent expansion and output-length mask.",
        "pyramid_pooling_fusion": "Adaptive-pool at several scales, apply branch Conv-Norm-ReLU, resize/concatenate, and apply fusion Conv-Norm-ReLU.",
        "spatial_2x2_token_downsample_projector": "Restore a 2D token grid, pad odd edges, pack each 2x2 neighborhood into channels, normalize, and apply a two-layer GELU projector.",
        "two_stage_stride2_feature_compression": "Apply two consecutive learned stride-2 convolutions while preserving the intermediate feature dependency.",
        "weight_standardized_conv_groupnorm_relu": "Standardize the raw kernel inside the timed closure, then execute Conv2d, GroupNorm and ReLU.",
        "projected_deformable_sampling_module": "Run the DCNv3 raw-input depthwise-conv, LayerNorm and GELU offset/mask branch; project values separately; apply grouped deformable sampling with per-group softmax masks; then output-project.",
        "periodic_neighbor_triplet_topology_construction": "From current Cartesian coordinates, periodic lattice and atom counts, construct the periodic radius graph, symmetric edges, geometry, swap map and center-sharing triplets.",
        "radial_edge_modulated_neighbor_sum": "Project the prepared radial basis with checkpoint weights, modulate same-forward edge messages, scatter-sum at target atoms and apply checkpoint scaling.",
        "triplet_basis_conditioned_edge_interaction": "Apply the checkpoint TripletInteraction boundary to prepared radial/circular bases, indexed edge triplets and same-forward edge messages.",
        "time_conditioned_residual_conv": "Two normalized spatial convolutions with an already-materialized timestep condition injected between them and a residual add.",
        "multiscale_skip_feature_fusion": "Concatenate an already-upsampled decoder feature with its same-resolution encoder skip, then execute the immediately following timestep-conditioned residual convolution block.",
        "temporal_pack_projector": "Pack four adjacent temporal tokens into channels, then apply bias-free Linear, GELU, and bias-free Linear; this is a projector contract, not a multimodal family.",
        "ffn_attention_conv_ffn_block": "Macaron FFN, bidirectional self-attention, and SeamlessM4T v2 left-causal gated depthwise convolution with post-convolution LayerNorm, followed by the second FFN and residual paths.",
        "postnorm_gelu_encoder_layer_separate_qkv_all_bias": "Complete two-post-norm encoder layer with separate biased Q/K/V, explicit additive attention bias, exact-GELU biased FFN, and two residual branches.",
        "prenorm_gelu_encoder_layer_separate_qkv_all_bias": "Complete pre-norm encoder layer with separate fully biased Q/K/V, explicit additive attention bias, exact-GELU biased FFN, and two residual branches.",
        "prenorm_gelu_encoder_layer_separate_qkv_key_bias_free": "Complete pre-norm encoder layer with separate Q/V-biased and K-bias-free projections, explicit additive attention bias, exact-GELU biased FFN, and two residual branches.",
        "prenorm_gelu_encoder_layer_fused_qkv_bias_aware": "Complete pre-norm encoder layer with fused biased QKV, explicit additive attention bias, exact-GELU biased FFN, and two residual branches.",
        "prenorm_gelu_encoder_layer_fused_qkv_bias_free": "Complete pre-norm encoder layer with fused bias-free QKV and output projection, explicit additive attention bias, exact-GELU biased FFN, and two residual branches.",
        "layerscale_swiglu_encoder_block": "Pre-LayerNorm bidirectional attention and SwiGLU feed-forward branches, each followed by learned LayerScale and a residual addition.",
    }
    return bodies.get(operation, "")


@dataclass(frozen=True)
class OperatorSpec:
    """Pure, answer-free declaration for one ``runner``. Carries NO callables (oracle/builder/eval are
    bound in kacobench.evaluation.l2.operator_bindings)."""

    runner: str
    generator: str | None  # L1/L2 generator name; None for L3 (checkpoint builders)
    input_keys: (
        dict[str, str] | Callable[[str | None], dict[str, str]]
    )  # static, or operation->keys
    card_body: str | Callable[[str | None], str]  # static, or operation->body
    public_param_keys: tuple[
        str, ...
    ] = ()  # operator-specific public params (added to _COMMON_*)
    # Solver-facing operation prose. ``None`` reuses card_body; explicit overrides remove private
    # input-generation/provenance hints while preserving the exact mathematical contract.
    handoff_body: str | Callable[[str | None], str] | None = None
    route_task: str | None = None  # L3 model_config.task discriminator; None for L1/L2
    l3_family: str | None = None  # L3 eval-spec family; None for L1/L2
    # ACTIVATION keys refreshed between official calls (operator/weights held fixed); the solver
    # card lists them. None => the whole input is refreshed. L3 entries leave the default ().
    activation_keys: tuple[str, ...] | None = ()

    def input_keys_for(self, operation: str | None) -> dict[str, str]:
        return (
            self.input_keys(operation)
            if callable(self.input_keys)
            else dict(self.input_keys)
        )

    def handoff_body_for(self, operation: str | None) -> str:
        body = self.card_body if self.handoff_body is None else self.handoff_body
        return body(operation) if callable(body) else body


# --------------------------------------------------------------------------- #
# THE REGISTRY — one entry per runner                                          #
# --------------------------------------------------------------------------- #
_SPECS: tuple[OperatorSpec, ...] = (
    # ==== L1 / L2 tensor operators ====
    OperatorSpec(
        runner="attention_kv_reference",
        generator="toy_attention",
        activation_keys=("q", "k", "v"),
        input_keys={
            "q": "tensor",
            "k": "tensor",
            "v": "tensor",
            "heads": "int",
            "kv_heads": "int",
            "window_size": "int",
            "kv_append_len": "int",
            "operation": "str",
            "training_forward": "bool",
            "dropout_p": "float",
            "dropout_seed": "int",
        },
        card_body=_attention_math,
        public_param_keys=(
            "qkv_distribution",
            "attention_focus_clusters",
            "attention_focus_scale",
            "attention_focus_noise",
            "attention_query_cluster",
            "v_token_tail_nu",
            "v_scale",
            "scale",
        ),
    ),
    OperatorSpec(
        runner="grouped_query_prefill_reference",
        generator="toy_attention",
        activation_keys=("q", "k", "v"),
        input_keys={
            "q": "tensor",
            "k": "tensor",
            "v": "tensor",
            "attention_scale": "float",
            "operation": "str",
        },
        card_body=_attention_math,
        public_param_keys=(
            "attention_focus_clusters",
            "attention_focus_scale",
            "attention_focus_noise",
            "attention_query_cluster",
            "v_token_tail_nu",
            "v_scale",
            "attention_scale",
        ),
    ),
    OperatorSpec(
        runner="grouped_query_decode_reference",
        generator="toy_grouped_query_decode",
        activation_keys=("q", "current_k", "current_v", "prior_k", "prior_v"),
        input_keys={
            "q": "tensor",
            "current_k": "tensor",
            "current_v": "tensor",
            "prior_k": "tensor",
            "prior_v": "tensor",
            "attention_scale": "float",
            "operation": "str",
        },
        card_body=(
            "Prepared-QKV grouped-query single-token decode core with cache append:\n\n"
            "    K_updated = concat(K_prior, K_current, sequence_axis)\n"
            "    V_updated = concat(V_prior, V_current, sequence_axis)\n"
            "    Context = softmax(Q @ grouped(K_updated).T * attention_scale) @ grouped(V_updated)\n\n"
            "The scored output concatenates Context, K_updated and V_updated. Projection, "
            "normalization, RoPE and output projection are outside this mechanism-core boundary."
        ),
        public_param_keys=("attention_scale",),
    ),
    OperatorSpec(
        runner="cross_attention_decoder_block_delta_reference",
        generator="toy_cross_attention_decoder_block",
        activation_keys=("decoder_x",),
        input_keys={
            "decoder_x": "tensor",
            "encoder_k": "tensor",
            "encoder_v": "tensor",
            "cross_norm_weight": "tensor",
            "cross_norm_bias": "tensor",
            "q_weight": "tensor",
            "q_bias": "tensor",
            "o_weight": "tensor",
            "o_bias": "tensor",
            "ff_norm_weight": "tensor",
            "ff_norm_bias": "tensor",
            "ff_in_weight": "tensor",
            "ff_in_bias": "tensor",
            "ff_out_weight": "tensor",
            "ff_out_bias": "tensor",
            "heads": "int",
            "d_kv": "int",
            "norm_eps": "float",
            "attention_scale": "float",
            "operation": "str",
        },
        card_body=(
            "One SeamlessM4T-v2 decoder cross-attention plus feed-forward update, scored "
            "without the unchanged decoder residual identity. The decoder query is "
            "bias-LayerNormed and projected to Q with bias; initialized fixed encoder K/V "
            "are reused with the checkpoint attention scale. Biased O projection and a second "
            "biased LayerNorm plus biased ReLU FFN produce the final update. All tensors and "
            "arithmetic use FP32 and dropout is disabled.\n"
        ),
        handoff_body=_CROSS_ATTENTION_DECODER_HANDOFF_BODY,
        public_param_keys=("norm_eps", "attention_scale"),
    ),
    OperatorSpec(
        runner="moe_path_reference",
        generator="toy_moe_dispatch",
        activation_keys=("x",),
        input_keys={
            "x": "tensor",
            "router": "tensor",
            "gate": "tensor",
            "up": "tensor",
            "down": "tensor",
            "top_k": "int",
            "operation": "str",
        },
        card_body=(
            "Top-k mixture-of-experts. Tokens are routed by a softmax over experts,\n"
            "each selected expert runs a SwiGLU FFN, and the outputs are combined by\n"
            "the (un-renormalized) router weights:\n\n"
            "    scores  = softmax(x @ W_router.T)\n"
            "    w, idx  = topk(scores, k)\n"
            "    ffn_e(x) = (silu(x @ gate_e.T) * (x @ up_e.T)) @ down_e.T\n"
            "    y_t     = sum_{e in idx(t)} w_{t,e} * ffn_e(x_t)\n"
        ),
        public_param_keys=(
            "routing_imbalance",
            "weight_distribution",
            "param_distribution",
            "scale",
        ),
    ),
    OperatorSpec(
        runner="shared_expert_moe_path_reference",
        generator="toy_shared_expert_moe_path",
        activation_keys=("x",),
        input_keys={
            "x": "tensor",
            "router": "tensor",
            "router_bias": "tensor",
            "routed_gate": "tensor",
            "routed_up": "tensor",
            "routed_down": "tensor",
            "shared_gate": "tensor",
            "shared_up": "tensor",
            "shared_down": "tensor",
            "shared_expert_gate": "tensor",
            "use_shared_expert_gate": "bool",
            "normalize_topk_prob": "bool",
            "routed_scaling_factor": "float",
            "top_k": "int",
            "operation": "str",
        },
        card_body=(
            "Top-k routed SwiGLU experts plus an always-on packed shared SwiGLU branch:\n\n"
            "    scores = softmax(x @ router.T + router_bias)\n"
            "    w,idx  = topk(scores,k)\n"
            "    w      = w  # active DeepSeek-OCR: norm_topk_prob=false\n"
            "    R      = sum_{e in idx} w_e * SwiGLU_e(x)\n"
            "    S      = SwiGLU_shared(x)\n"
            "    return R + S\n\n"
            "The active DeepSeek-OCR contract uses top-6 routing without post-top-k renormalization and two always-on shared "
            "experts represented as one width-2 packed branch. It has no sigmoid shared-branch "
            "gate. The return excludes the enclosing residual.\n"
        ),
        handoff_body=_SHARED_EXPERT_MOE_HANDOFF_BODY,
        public_param_keys=(
            "shared_intermediate_size",
            "shared_expert_multiplier",
            "input_profile",
        ),
    ),
    OperatorSpec(
        runner="convolution_reference",
        generator="toy_convolution",
        activation_keys=("x",),
        input_keys=_conv_input_keys,  # operation-dependent
        card_body=_conv_math,
        public_param_keys=(
            "conv_padding_mode",
            "kernel_distribution",
            "scale",
            "weight_distribution",
            "ssm_dt_min",
            "ssm_dt_max",
        ),
    ),
    OperatorSpec(
        runner="frozen_positionwise_reference",
        generator="frozen_positionwise",
        activation_keys=("x",),
        input_keys=_frozen_positionwise_input_keys,
        card_body=_frozen_positionwise_card,
        public_param_keys=("activation_variant", "input_profile"),
    ),
    OperatorSpec(
        runner="frozen_qwen18_decoder_layer_reference",
        generator="frozen_qwen18_decoder_layer",
        activation_keys=("hidden", "prior_k", "prior_v"),
        input_keys=_frozen_qwen18_decoder_input_keys,
        card_body=(
            "Complete Qwen-1.8B decoder layer: RMSNorm, one packed biased QKV "
            "projection, FP32 full-width split-half RoPE restored to Q/K dtype, causal MHA, bias-free output projection and residual, "
            "then RMSNorm and bias-free w1*SiLU(w2) FFN with the second residual."
        ),
        public_param_keys=("rope_theta", "norm_eps"),
    ),
    OperatorSpec(
        runner="frozen_pairwise_reference",
        generator="frozen_pairwise",
        activation_keys=(),
        input_keys=_frozen_pairwise_input_keys,
        card_body=_frozen_pairwise_card,
        public_param_keys=(
            "input_profile",
            "attention_mask_version",
            "attention_mask_profile",
            "axis_size",
            "norm_eps",
            "scale",
        ),
    ),
    OperatorSpec(
        runner="frozen_persistent_state_reference",
        generator="frozen_persistent_state",
        activation_keys=(),
        input_keys=_frozen_state_input_keys,
        card_body=_frozen_state_card,
        public_param_keys=("norm_eps",),
    ),
    OperatorSpec(
        runner="frozen_structural_reference",
        generator="frozen_structural",
        activation_keys=(),
        input_keys=_frozen_structural_input_keys,
        card_body=_frozen_structural_card,
        public_param_keys=("norm_eps", "attention_mask_profile", "axis_size"),
    ),
    # ==== L3 real-checkpoint operators (route_task + l3_family; generator=None) ====
    OperatorSpec(
        runner="causal_lm_config_reference",
        generator=None,
        input_keys={
            "input_ids": "tensor",
            "module": "module",
            "phase": "str",
            "kv_len": "int",
            "model_config": "dict",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        card_body="",
        route_task=None,
        l3_family="lm",  # dense LM: no task discriminator (default)
    ),
    OperatorSpec(
        runner="generation_reference",
        generator=None,
        input_keys={
            "input_ids": "tensor",
            "module": "module",
            "gen_kwargs": "dict",
            "model_config": "dict",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        card_body="",
        route_task="lambada_generation",
        l3_family="lambada_generation",
    ),
    OperatorSpec(
        runner="frozen_text_generation_reference",
        generator=None,
        input_keys={
            "input_ids": "tensor",
            "module": "module",
            "gen_kwargs": "dict",
            "model_config": "dict",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        card_body="",
        route_task="frozen_text_generation",
        l3_family="frozen_text_generation",
    ),
    OperatorSpec(
        runner="frozen_likelihood_reference",
        generator=None,
        input_keys={
            "input_ids": "tensor",
            "module": "module",
            "phase": "str",
            "kv_len": "int",
            "model_config": "dict",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        card_body="",
        route_task="frozen_likelihood",
        l3_family="frozen_likelihood",
    ),
    OperatorSpec(
        runner="frozen_image_embedding_reference",
        generator=None,
        input_keys={
            "pixel_values": "tensor",
            "module": "module",
            "embedding_dim": "int",
            "batch_size": "int",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        card_body="",
        route_task="frozen_image_knn",
        l3_family="frozen_image_knn",
    ),
    OperatorSpec(
        runner="frozen_pathology_embedding_reference",
        generator=None,
        input_keys={
            "pixel_values": "tensor",
            "module": "module",
            "embedding_dim": "int",
            "batch_size": "int",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        card_body="",
        route_task="frozen_pathology_knn",
        l3_family="frozen_pathology_knn",
    ),
    OperatorSpec(
        runner="frozen_weather_rollout",
        generator=None,
        input_keys={
            "x": "tensor",
            "statics": "tensor",
            "climates": "tensor",
            "input_time": "tensor",
            "lead_time": "tensor",
            "module": "module",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        card_body="",
        route_task="frozen_weather_rollout",
        l3_family="frozen_weather_rollout",
    ),
    OperatorSpec(
        runner="frozen_sequence_embedding_reference",
        generator=None,
        input_keys={
            "input_ids": "tensor",
            "attention_mask": "tensor",
            "module": "module",
            "embedding_dim": "int",
            "batch_size": "int",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        card_body="",
        route_task="frozen_sequence_knn",
        l3_family="frozen_sequence_knn",
    ),
    OperatorSpec(
        runner="frozen_segmentation_forward_postprocess",
        generator=None,
        input_keys={
            "pixel_values": "tensor",
            "original_size": "tensor",
            "module": "module",
            "num_classes": "int",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        card_body="",
        route_task="frozen_segmentation",
        l3_family="frozen_segmentation",
    ),
    OperatorSpec(
        runner="frozen_yolox_forward_postprocess",
        generator=None,
        input_keys={
            "pixel_values": "tensor",
            "scale": "tensor",
            "original_size": "tensor",
            "module": "module",
            "num_classes": "int",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        card_body="",
        route_task="frozen_yolox",
        l3_family="frozen_yolox",
    ),
    OperatorSpec(
        runner="graph_property_regression_reference",
        generator=None,
        input_keys={
            "attn_bias": "tensor",
            "attn_edge_type": "tensor",
            "spatial_pos": "tensor",
            "in_degree": "tensor",
            "out_degree": "tensor",
            "x": "tensor",
            "edge_input": "tensor",
            "module": "module",
            "batch_size": "int",
            "model_kind": "str",
        },
        card_body="",
        route_task="graph_property_regression",
        l3_family="graph_property_regression",
    ),
    OperatorSpec(
        runner="mattergen_denoiser_reference",
        generator=None,
        input_keys={
            "pos": "tensor",
            "cell": "tensor",
            "atomic_numbers": "tensor",
            "num_atoms": "tensor",
            "num_nodes": "tensor",
            "batch": "tensor",
            "ptr": "tensor",
            "timestep": "tensor",
            "module": "module",
            "phase": "str",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        card_body="",
        route_task="GemNetTDenoiser.forward",
        l3_family="mattergen_denoiser",
    ),
    OperatorSpec(
        runner="protein_dms_reference",
        generator=None,
        input_keys={
            "input_ids": "tensor",
            "positions": "tensor",
            "wildtype_token_ids": "tensor",
            "mutant_token_ids": "tensor",
            "module": "module",
            "model_kind": "str",
            "vocab_size": "int",
        },
        card_body="",
        route_task="proteingym_single_mutation_12_assays",
        l3_family="protein_dms",
    ),
    OperatorSpec(
        runner="frozen_multimodal_generate",
        generator=None,
        input_keys={
            "input_ids": "tensor",
            "pixel_values": "tensor",
            "attention_mask": "tensor",
            "images_seq_mask": "tensor",
            "images_emb_mask": "tensor",
            "module": "module",
            "gen_kwargs": "dict",
            "pad_token_id": "int",
            "bos_token_id": "int",
            "eos_token_id": "int",
            "phase": "str",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        public_param_keys=("do_sample", "max_new_tokens"),
        card_body="",
        route_task="frozen_multimodal_generate",
        l3_family="frozen_multimodal_generate",
    ),
    OperatorSpec(
        runner="frozen_diffusion_pipeline_generate",
        generator=None,
        input_keys={
            "prompt_utf8": "tensor",
            "latents": "tensor",
            "module": "module",
            "gen_kwargs": "dict",
            "phase": "str",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        public_param_keys=("num_inference_steps", "guidance_scale"),
        card_body="",
        route_task="frozen_diffusion_generate",
        l3_family="frozen_diffusion_generate",
    ),
    OperatorSpec(
        runner="frozen_audio_mc_generate",
        generator=None,
        input_keys={
            "input_ids": "tensor",
            "attention_mask": "tensor",
            "input_features": "tensor",
            "module": "module",
            "gen_kwargs": "dict",
            "phase": "str",
            "model_kind": "str",
            "model_config": "dict",
            "_dtype": "dtype",
        },
        public_param_keys=("do_sample", "max_new_tokens"),
        card_body="",
        route_task="frozen_audio_mc_generate",
        l3_family="frozen_audio_mc_generate",
    ),
    OperatorSpec(
        runner="frozen_speech_to_speech_generate",
        generator=None,
        input_keys={
            "input_features": "tensor",
            "attention_mask": "tensor",
            "module": "module",
            "gen_kwargs": "dict",
            "sample_rate": "int",
            "phase": "str",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        public_param_keys=(
            "source_language",
            "target_language",
            "do_sample",
            "max_new_tokens",
        ),
        card_body="",
        route_task="frozen_speech_to_speech_generate",
        l3_family="frozen_speech_to_speech_generate",
    ),
    OperatorSpec(
        runner="frozen_document_generate",
        generator=None,
        input_keys={
            "image_rgb": "tensor",
            "prompt_utf8": "tensor",
            "module": "module",
            "phase": "str",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        public_param_keys=(
            "raster_dpi",
            "base_size",
            "image_size",
            "max_new_tokens",
            "crop_mode",
        ),
        card_body="",
        route_task="frozen_document_generate",
        l3_family="frozen_document_generate",
    ),
    OperatorSpec(
        runner="frozen_multimodal_caption_reference",
        generator=None,
        input_keys={
            "pixel_values": "tensor",
            "input_ids": "tensor",
            "attention_mask": "tensor",
            "image_embeds_position_mask": "tensor",
            "module": "module",
            "gen_kwargs": "dict",
            "phase": "str",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        card_body="",
        route_task="frozen_multimodal_caption",
        l3_family="frozen_multimodal_caption",
    ),
    OperatorSpec(
        runner="frozen_video_generate",
        generator=None,
        input_keys={
            "input_ids": "tensor",
            "pixel_values": "tensor",
            "module": "module",
            "gen_kwargs": "dict",
            "context_length": "int",
            "phase": "str",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        public_param_keys=("frame_count", "do_sample", "max_new_tokens"),
        card_body="",
        route_task="frozen_video_generate",
        l3_family="frozen_video_generate",
    ),
    OperatorSpec(
        runner="seq2seq_asr_reference",
        generator=None,
        input_keys={
            "input_features": "tensor",
            "attention_mask": "tensor_or_none",
            "module": "module",
            "gen_kwargs": "dict",
            "vocab_size": "int",
            "max_generated_tokens": "int",
            "sampling_rate": "int",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        card_body="",
        route_task="librispeech_whisper_asr",
        l3_family="seq2seq_asr",
    ),
    OperatorSpec(
        runner="crossencoder_rerank_reference",
        generator=None,
        input_keys={
            "input_ids": "tensor",
            "attention_mask": "tensor",
            "token_type_ids": "tensor",
            "module": "module",
            "batch_size": "int",
            "max_length": "int",
            "model_config": "dict",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        card_body="",
        route_task="crossencoder_rerank",
        l3_family="crossencoder_rerank",
    ),
    OperatorSpec(
        runner="state_space_lm_reference",
        generator=None,
        input_keys={
            "input_ids": "tensor",
            "module": "module",
            "model_kind": "str",
            "_dtype": "dtype",
        },
        card_body="",
        route_task="state_space_lm",
        l3_family="ssm",
    ),
)

REGISTRY: dict[str, OperatorSpec] = {}
_ROUTE_TASK_TO_FAMILY: dict[str, str] = {}
# generator name -> static activation_keys (fields refreshed between calls). Built from the same
# registry entries so kacobench.case_spec.activation_keys (which is generator-keyed) reads ONE source.
_GENERATOR_ACTIVATION_KEYS: dict[str, tuple[str, ...] | None] = {}
for _spec in _SPECS:
    REGISTRY[_spec.runner] = _spec
    if _spec.route_task is not None:
        _ROUTE_TASK_TO_FAMILY[_spec.route_task] = _spec.l3_family
    if _spec.generator is not None:
        _GENERATOR_ACTIVATION_KEYS[_spec.generator] = _spec.activation_keys
del _spec


# --------------------------------------------------------------------------- #
# lookups (pure data; keyed by runner / model_config.task)                     #
# --------------------------------------------------------------------------- #
def input_keys_for(meta: dict) -> dict[str, str] | None:
    """Ordered {key: type_tag} for this case's runner (resolving operation-dependent keys). None when
    the runner has no registry entry (fail-safe: the caller falls back to the card note). The
    operation discriminator is read from ``parameters.operation`` (public, allow-listed)."""
    runner = meta.get("runner", "")
    if runner in _EXTERNAL_INPUT_KEYS:
        return dict(_EXTERNAL_INPUT_KEYS[runner])
    spec = REGISTRY.get(runner)
    if spec is None:
        return None
    parameters = meta.get("parameters") or {}
    operation = parameters.get("operation")
    keys = dict(spec.input_keys_for(operation))
    # A few frozen L2 semantics are explicit, case-level switches rather than
    # universal fields of the shared operation.  Declare them only when the
    # case freezes them so materialized cases that use the default contract do
    # not acquire nonexistent inputs.
    if meta.get("runner") == "frozen_structural_reference":
        for name, type_tag in (
            ("compute_dtype_policy", "str"),
            ("fp16_safety_clamp", "bool"),
        ):
            if name in parameters:
                keys[name] = type_tag
    return keys


def route_task_family(meta: dict) -> str:
    """The L3 eval-spec family for a task_accuracy meta, via the model_config.task discriminator.
    FAIL-CLOSED: an ABSENT task defaults to dense LM ('lm'); a NON-EMPTY UNKNOWN task raises (a
    misspelled/new task must be declared as a route_task in the registry, not silently graded as an
    LM on the wrong builder/eval path)."""
    task = (meta.get("parameters") or {}).get("model_config", {}).get("task")
    if task is None or task == "":
        return "lm"
    family = _ROUTE_TASK_TO_FAMILY.get(task)
    if family is None:
        raise ValueError(
            f"unknown L3 model_config.task {task!r} — declare it as a route_task in "
            f"kacobench.operators._SPECS (known: {sorted(_ROUTE_TASK_TO_FAMILY)})"
        )
    return family


def public_param_keys_for_runner(runner: str | None) -> tuple[str, ...]:
    """The public param allow-list for a runner = _COMMON_PARAM_KEYS ∪ the operator's own keys.
    FAIL-CLOSED: ``runner=None`` (a caller with no runner in hand) keeps the FULL union
    across all operators; but a NON-EMPTY UNKNOWN runner raises — a misspelled/undeclared runner must
    not silently receive the entire union (that would leak every operator's public params onto a case
    it doesn't own). A new runner must be declared in the registry first."""
    if runner is None or runner == "":
        return all_public_param_keys()
    if runner in _EXTERNAL_PUBLIC_PARAM_KEYS:
        return tuple(_COMMON_PARAM_KEYS) + _EXTERNAL_PUBLIC_PARAM_KEYS[runner]
    if runner not in REGISTRY:
        raise ValueError(
            f"unknown runner {runner!r} — declare its public boundary in "
            f"kacobench.operators before projecting its parameters "
            f"(known: {sorted(set(REGISTRY) | set(_EXTERNAL_PUBLIC_PARAM_KEYS))})"
        )
    return tuple(_COMMON_PARAM_KEYS) + REGISTRY[runner].public_param_keys


def all_public_param_keys() -> tuple[str, ...]:
    """Union of _COMMON_PARAM_KEYS + every operator's public_param_keys."""
    keys: list[str] = list(_COMMON_PARAM_KEYS)
    seen = set(keys)
    for spec in _SPECS:
        for k in spec.public_param_keys:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    return tuple(keys)


def activation_keys_for_generator(generator: str) -> tuple[str, ...] | None:
    """The STATIC activation keys for a generator (empty tuple = unknown generator)."""
    return _GENERATOR_ACTIVATION_KEYS.get(generator, ())
