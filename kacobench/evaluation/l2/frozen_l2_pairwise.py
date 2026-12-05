# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Reference oracles for the frozen L2 pairwise contracts.

The functions in this module deliberately keep four boundaries separate:
prepared-QKV attention, structural-bias construction, projected cross attention,
and structured visibility masks.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


# This function adapts Graphormer GraphAttnBias.forward from
# graphormer/modules/graphormer_layers.py,
# revision b8ef0317f45714ab41d6089b5f8d7fc48ed45242.
# Copyright (c) Microsoft Corporation.
# Copyright (c) Facebook, Inc. and its affiliates.
# Modified for KACoBench: functional single-graph inputs, einsum transforms
# and explicit valid-hop masking.
# MIT for the adapted portion: see THIRD_PARTY_LICENSES/Graphormer.txt
# and THIRD_PARTY_NOTICES.md.
def _structural_bias(ci: dict[str, Any], dtype: torch.dtype) -> torch.Tensor:
    distance = ci["shortest_path"].long()
    distance_table = ci["distance_table"].to(torch.float32)
    edge_table = ci["edge_table"].to(torch.float32)
    edge_input = ci["edge_input"].long()
    transforms = ci["edge_distance_transform"].float()
    if edge_input.ndim != 4:
        raise ValueError("Graphormer edge_input must preserve [node,node,hop,feature]")
    embedded = edge_table[edge_input].mean(dim=-2)
    transformed = torch.einsum("ijmh,mhk->ijmk", embedded, transforms)
    hop_count = torch.where(distance > 1, distance - 1, distance)
    hop_count = hop_count.clamp(0, edge_input.shape[-2])
    valid_hops = torch.arange(
        edge_input.shape[-2], device=edge_input.device
    ) < hop_count.unsqueeze(-1)
    edge_bias = (transformed * valid_hops.unsqueeze(-1)).sum(dim=-2)
    edge_bias = edge_bias / hop_count.clamp_min(1).unsqueeze(-1)
    node_bias = distance_table[:, distance] + edge_bias.permute(2, 0, 1)
    # GraphNodeFeature, including in/out-degree centrality, belongs to the
    # hidden-state handoff.  The timed attention-bias module contains only
    # spatial/edge encodings plus the virtual graph-token metadata.
    heads, nodes, _ = node_bias.shape
    bias = torch.zeros(heads, nodes + 1, nodes + 1, device=node_bias.device)
    bias[:, 1:, 1:] = node_bias
    token_bias = ci["graph_token_bias"].float()
    bias[:, 0, :] = token_bias[:, None]
    bias[:, 1:, 0] = token_bias[:, None]
    return bias.to(dtype)


def _attention(q, k, v, bias, *, dtype, softmax_in_fp32: bool = False):
    scores = torch.matmul(q, k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    scores = scores + bias.to(scores.dtype)
    if softmax_in_fp32:
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    else:
        probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v).to(dtype)


def _rms_norm(x, weight, eps):
    xf = x.float()
    normalized = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (normalized * weight.float()).to(x.dtype)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


def _partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply RoPE to the checkpoint-defined leading subspace only.

    Formal packages may retain FP32 rotary tables even when the projected Q/K
    tensors are BF16.  That is the exact Qwen-1.8B boundary: rotate in FP32,
    then restore the projected tensor dtype before cache update and attention.
    When the tables already share ``x.dtype``, rotation runs in that dtype.
    """
    rotary_dim = cos.shape[-1]
    if rotary_dim <= 0 or rotary_dim > x.shape[-1] or rotary_dim % 2:
        raise ValueError("invalid partial-RoPE geometry")
    compute_dtype = torch.promote_types(
        x.dtype, torch.promote_types(cos.dtype, sin.dtype)
    )
    rotated = _rope(
        x[..., :rotary_dim].to(compute_dtype),
        cos.to(compute_dtype),
        sin.to(compute_dtype),
    ).to(x.dtype)
    return torch.cat([rotated, x[..., rotary_dim:]], dim=-1)


_PROJECTED_BIDIRECTIONAL = {
    "bidirectional_mha",
    "prenorm_bidirectional_mha_layerscale",
    "prenorm_bidirectional_mha_separate_qkv_all_bias",
    "prenorm_bidirectional_mha_separate_qkv_key_bias_free",
    "prenorm_bidirectional_mha_fused_qkv_bias_aware",
    "prenorm_bidirectional_mha_fused_qkv_bias_free",
}

_PRENORM_BIDIRECTIONAL_SEPARATE = {
    "prenorm_bidirectional_mha_separate_qkv_all_bias",
    "prenorm_bidirectional_mha_separate_qkv_key_bias_free",
}
_PRENORM_BIDIRECTIONAL_FUSED = {
    "prenorm_bidirectional_mha_fused_qkv_bias_aware",
    "prenorm_bidirectional_mha_fused_qkv_bias_free",
}

_PROJECTED_CAUSAL = {
    "projected_mha_prefill",
    "packed_qkv_projected_mha_prefill",
    "projected_mha_decode_cache_update",
    "projected_mha_decode_cache_update_key_bias_free",
    "projected_rope_separate_qkv_prefill",
    "projected_rope_separate_qkv_decode_cache_update",
    "projected_rope_packed_qkv_prefill",
    "projected_rope_packed_qkv_decode_cache_update",
    "output_gated_projected_gqa_prefill",
    "output_gated_projected_gqa_decode",
    "projected_nope_gqa_prefill",
    "projected_nope_gqa_decode",
    "projected_qknorm_gqa_prefill",
    "projected_qknorm_gqa_decode",
}


def _decomposed_relative_attention(
    grid: torch.Tensor,
    ci: dict[str, Any],
) -> torch.Tensor:
    """Projected 2D attention over one global grid or a batch of windows."""
    heads = int(ci["heads"])
    height, width = grid.shape[1:3]
    hidden_size = grid.shape[-1]
    dim = hidden_size // heads
    # The final DeepSeek-OCR SAM path enters this module with an FP32 grid and
    # BF16 checkpoint parameters under CUDA BF16 autocast.  Do not force an
    # all-FP32 path here.  CPU validation has no CUDA autocast, so it emulates
    # the same linear-input promotion only on CPU.
    projected_input = (
        grid.to(ci["qkv_weight"].dtype)
        if grid.device.type == "cpu" and grid.dtype != ci["qkv_weight"].dtype
        else grid
    )
    q, k, v = F.linear(projected_input, ci["qkv_weight"], ci["qkv_bias"]).chunk(3, -1)
    q, k, v = [
        tensor.view(tensor.shape[0], height, width, heads, dim).permute(0, 3, 1, 2, 4)
        for tensor in (q, k, v)
    ]
    qh = torch.arange(height, device=grid.device)[:, None]
    kh = torch.arange(height, device=grid.device)[None, :]
    qw = torch.arange(width, device=grid.device)[:, None]
    kw = torch.arange(width, device=grid.device)[None, :]

    def relative_table(value: torch.Tensor, size: int) -> torch.Tensor:
        target = 2 * size - 1
        if value.shape[0] == target:
            return value
        return (
            F.interpolate(
                value.transpose(0, 1).unsqueeze(0),
                size=target,
                mode="linear",
                align_corners=False,
            )
            .squeeze(0)
            .transpose(0, 1)
        )

    # Official SAM indexing is query minus key, centered at size - 1.
    rel_h = relative_table(ci["rel_height"], height)[(qh - kh + height - 1).long()]
    rel_w = relative_table(ci["rel_width"], width)[(qw - kw + width - 1).long()]
    rel_h_score = torch.einsum("bhqwd,qkd->bhqwk", q, rel_h).unsqueeze(-1)
    rel_w_score = torch.einsum("bhqwd,wvd->bhqwv", q, rel_w).unsqueeze(-2)
    attention_bias = (rel_h_score + rel_w_score).reshape(
        grid.shape[0],
        heads,
        height * width,
        height * width,
    )
    context = F.scaled_dot_product_attention(
        q.reshape(grid.shape[0], heads, height * width, dim),
        k.reshape(grid.shape[0], heads, height * width, dim),
        v.reshape(grid.shape[0], heads, height * width, dim),
        attn_mask=attention_bias,
    )
    merged = context.view(grid.shape[0], heads, height, width, dim)
    merged = merged.permute(0, 2, 3, 1, 4).reshape_as(grid)
    return F.linear(merged, ci["out_weight"], ci["out_bias"])


def pairwise_output(meta: dict, ci: dict[str, Any], dtype: torch.dtype) -> torch.Tensor:
    """Evaluate one frozen pairwise contract and return its scored tensor."""
    operation = str(ci.get("operation") or meta.get("operation"))
    if operation == "graph_structural_attention_bias":
        return _structural_bias(ci, dtype)
    if operation == "decomposed_2d_relative_position_attention":
        hidden = ci["hidden"]
        height, width = int(ci["height"]), int(ci["width"])
        grid = hidden.view(hidden.shape[0], height, width, hidden.shape[-1])
        window = int(ci.get("window_size", 0))
        if window <= 0:
            return _decomposed_relative_attention(grid, ci).reshape_as(hidden)

        pad_h = (window - height % window) % window
        pad_w = (window - width % window) % window
        padded = F.pad(grid.permute(0, 3, 1, 2), (0, pad_w, 0, pad_h)).permute(
            0, 2, 3, 1
        )
        padded_h, padded_w = padded.shape[1:3]
        windows = (
            padded.view(
                hidden.shape[0],
                padded_h // window,
                window,
                padded_w // window,
                window,
                hidden.shape[-1],
            )
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(-1, window, window, hidden.shape[-1])
        )
        attended = _decomposed_relative_attention(windows, ci)
        restored = (
            attended.view(
                hidden.shape[0],
                padded_h // window,
                padded_w // window,
                window,
                window,
                hidden.shape[-1],
            )
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(hidden.shape[0], padded_h, padded_w, hidden.shape[-1])
        )
        return restored[:, :height, :width].reshape_as(hidden)
    if operation == "latent_query_cross_attention_resampler":
        if str(ci.get("visibility_policy", "causal_no_mask")) != "causal_no_mask":
            raise ValueError(
                "Kosmos-2 resampler requires the frozen causal_no_mask visibility policy"
            )
        latent = ci["latent_queries"].float()
        source = torch.cat([ci["vision_tokens"].float(), latent], 1)
        heads = int(ci["heads"])
        dim = latent.shape[-1] // heads
        q = (
            F.linear(latent, ci["q_weight"].float(), ci["q_bias"].float())
            .view(latent.shape[0], latent.shape[1], heads, dim)
            .transpose(1, 2)
        )
        k = (
            F.linear(source, ci["k_weight"].float(), ci["k_bias"].float())
            .view(source.shape[0], source.shape[1], heads, dim)
            .transpose(1, 2)
        )
        v = (
            F.linear(source, ci["v_weight"].float(), ci["v_bias"].float())
            .view(source.shape[0], source.shape[1], heads, dim)
            .transpose(1, 2)
        )
        # The pinned Kosmos-2 SDPA runtime executes this mask-free cross-attention
        # with is_causal=True. Although surprising for a resampler, this is the
        # real frozen L3 dependency and is therefore part of the L2 contract.
        context = (
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
            .transpose(1, 2)
            .reshape_as(latent)
        )
        return F.linear(context, ci["out_weight"].float(), ci["out_bias"].float()).to(
            dtype
        )
    if operation in {
        "projected_innernorm_causal_mha_prefill",
        "projected_innernorm_causal_mha_decode",
    }:
        hidden = ci["hidden"].float()
        heads = int(ci["heads"])
        dim = hidden.shape[-1] // heads
        q = F.linear(hidden, ci["q_weight"].float(), ci["q_bias"].float())
        k = F.linear(hidden, ci["k_weight"].float(), ci["k_bias"].float())
        v = F.linear(hidden, ci["v_weight"].float(), ci["v_bias"].float())
        q, k, v = [
            t.view(t.shape[0], t.shape[1], heads, dim).transpose(1, 2)
            for t in (q, k, v)
        ]
        keys = torch.cat([ci["prior_k"].float(), k], 2)
        values = torch.cat([ci["prior_v"].float(), v], 2)
        scores = torch.matmul(q, keys.transpose(-1, -2)) * (dim**-0.5)
        if hidden.shape[1] > 1:
            causal = torch.tril(
                torch.ones(
                    hidden.shape[1],
                    keys.shape[2],
                    device=hidden.device,
                    dtype=torch.bool,
                ),
                diagonal=keys.shape[2] - hidden.shape[1],
            )
            scores = scores.masked_fill(
                ~causal.view(1, 1, hidden.shape[1], -1), float("-inf")
            )
        context = (
            torch.matmul(torch.softmax(scores, -1), values)
            .transpose(1, 2)
            .reshape_as(hidden)
        )
        context = F.layer_norm(
            context,
            (context.shape[-1],),
            ci["inner_norm_weight"].float(),
            ci["inner_norm_bias"].float(),
            float(ci["norm_eps"]),
        )
        branch = F.linear(context, ci["out_weight"].float(), ci["out_bias"].float())
        if operation.endswith("decode"):
            return torch.cat(
                [branch.reshape(-1), keys.reshape(-1), values.reshape(-1)]
            ).to(dtype)
        return branch.to(dtype)
    if operation in {
        "bidirectional_self_attention",
        "group_structured_causal_attention",
    }:
        return _attention(ci["q"], ci["k"], ci["v"], ci["additive_bias"], dtype=dtype)
    if operation == "prenorm_projected_cross_attention":
        x = ci["decoder_hidden"].float()
        norm = F.layer_norm(
            x,
            (x.shape[-1],),
            weight=ci["norm_weight"].float(),
            bias=ci["norm_bias"].float(),
            eps=float(ci["norm_eps"]),
        )
        source = ci["encoder_hidden"].float()
        heads = int(ci["heads"])
        dim = x.shape[-1] // heads
        q = (
            F.linear(norm, ci["q_weight"].float(), ci["q_bias"].float())
            .view(x.shape[0], x.shape[1], heads, dim)
            .transpose(1, 2)
        )
        k = (
            F.linear(source, ci["k_weight"].float(), ci["k_bias"].float())
            .view(x.shape[0], source.shape[1], heads, dim)
            .transpose(1, 2)
        )
        v = (
            F.linear(source, ci["v_weight"].float(), ci["v_bias"].float())
            .view(x.shape[0], source.shape[1], heads, dim)
            .transpose(1, 2)
        )
        q = q * float(ci["attention_scale"])
        scores = torch.matmul(q, k.transpose(-1, -2))
        context = torch.matmul(torch.softmax(scores.float(), dim=-1).type_as(scores), v)
        merged = context.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
        return F.linear(merged, ci["o_weight"].float(), ci["o_bias"].float()).to(dtype)

    if operation == "cross_attention_fixed_kv_reuse":
        x = ci["decoder_hidden"].float()
        normed = F.layer_norm(
            x,
            (x.shape[-1],),
            weight=ci["norm_weight"].float(),
            bias=ci["norm_bias"].float(),
            eps=float(ci["norm_eps"]),
        )
        heads = int(ci["heads"])
        dim = x.shape[-1] // heads
        q = (
            F.linear(
                normed,
                ci["q_weight"].float(),
                ci["q_bias"].float(),
            )
            .view(x.shape[0], x.shape[1], heads, dim)
            .transpose(1, 2)
        )
        q = q * float(ci["attention_scale"])
        scores = torch.matmul(q, ci["encoder_k"].float().transpose(-1, -2))
        context = torch.matmul(torch.softmax(scores, dim=-1), ci["encoder_v"].float())
        merged = context.transpose(1, 2).reshape_as(x)
        return F.linear(merged, ci["o_weight"].float(), ci["o_bias"].float()).to(dtype)

    if operation in _PROJECTED_BIDIRECTIONAL:
        x = ci["hidden"]
        if operation == "bidirectional_mha":
            q = F.linear(x, ci["q_weight"], ci["q_bias"])
            k = F.linear(x, ci["k_weight"], ci["k_bias"])
            v = F.linear(x, ci["v_weight"], ci["v_bias"])
        elif operation in _PRENORM_BIDIRECTIONAL_SEPARATE:
            x = F.layer_norm(
                x,
                (x.shape[-1],),
                ci["norm_weight"],
                ci["norm_bias"],
                float(ci["norm_eps"]),
            )
            q = F.linear(x, ci["q_weight"], ci["q_bias"])
            k = F.linear(
                x,
                ci["k_weight"],
                ci["k_bias"] if "k_bias" in ci else None,
            )
            v = F.linear(x, ci["v_weight"], ci["v_bias"])
        elif operation in _PRENORM_BIDIRECTIONAL_FUSED:
            x = F.layer_norm(
                x,
                (x.shape[-1],),
                ci["norm_weight"],
                ci["norm_bias"],
                float(ci["norm_eps"]),
            )
            q, k, v = F.linear(
                x,
                ci["qkv_weight"],
                ci["qkv_bias"] if "qkv_bias" in ci else None,
            ).chunk(3, dim=-1)
        else:
            x = F.layer_norm(
                x,
                (x.shape[-1],),
                weight=ci["norm_weight"],
                bias=ci["norm_bias"],
                eps=float(ci["norm_eps"]),
            )
            q, k, v = F.linear(x, ci["qkv_weight"], ci["qkv_bias"]).chunk(3, dim=-1)
        heads = int(ci["heads"])
        dim = x.shape[-1] // heads
        q, k, v = [
            t.view(t.shape[0], t.shape[1], heads, dim).transpose(1, 2)
            for t in (q, k, v)
        ]
        context = _attention(q, k, v, ci["additive_bias"], dtype=q.dtype)
        branch = F.linear(
            context.transpose(1, 2).reshape_as(x),
            ci["out_weight"],
            ci["out_bias"] if "out_bias" in ci else None,
        )
        if operation == "prenorm_bidirectional_mha_layerscale":
            branch = branch * ci["branch_scale"]
        return branch.to(dtype)

    if operation in _PROJECTED_CAUSAL:
        is_plain_mha = operation in {
            "projected_mha_prefill",
            "projected_mha_decode_cache_update",
            "projected_mha_decode_cache_update_key_bias_free",
        }
        # Plain projected MHA is the formal OPT path.  Its package precision
        # contract is BF16 with autocast disabled and no explicit casts, so the
        # timed operator must not silently promote activations or parameters to
        # FP32 and cast only the final result back to BF16.
        hidden = ci["hidden"]
        if operation == "packed_qkv_projected_mha_prefill":
            normed = F.layer_norm(
                hidden,
                (hidden.shape[-1],),
                ci["norm_weight"],
                ci["norm_bias"],
                float(ci["norm_eps"]),
            )
            packed = torch.matmul(normed, ci["packed_qkv_weight"])
            packed = packed + ci["packed_qkv_bias"]
            q, k, v = packed.chunk(3, dim=-1)
            heads = int(ci["heads"])
            dim = q.shape[-1] // heads
            q, k, v = [
                value.view(value.shape[0], value.shape[1], heads, dim).transpose(1, 2)
                for value in (q, k, v)
            ]
            scores = torch.matmul(q, k.transpose(-1, -2)) * float(ci["attention_scale"])
            causal = torch.tril(
                torch.ones(q.shape[2], k.shape[2], device=q.device, dtype=torch.bool)
            )
            scores = scores.masked_fill(
                ~causal.view(1, 1, q.shape[2], k.shape[2]), float("-inf")
            )
            context = torch.matmul(torch.softmax(scores, dim=-1), v)
            merged = context.transpose(1, 2).reshape_as(hidden)
            return (torch.matmul(merged, ci["out_weight"]) + ci["out_bias"]).to(dtype)
        if operation in {
            "projected_rope_packed_qkv_prefill",
            "projected_rope_packed_qkv_decode_cache_update",
        }:
            normed = _rms_norm(hidden, ci["norm_weight"], float(ci["norm_eps"]))
            q, k, v = F.linear(
                normed, ci["packed_qkv_weight"], ci["packed_qkv_bias"]
            ).chunk(3, dim=-1)
            heads = int(ci["heads"])
            dim = q.shape[-1] // heads
            q, k, v = [
                value.view(value.shape[0], value.shape[1], heads, dim).transpose(1, 2)
                for value in (q, k, v)
            ]
            rotary_dim = ci["rope_cos"].shape[-1]
            cos = ci["rope_cos"].view(1, 1, hidden.shape[1], rotary_dim)
            sin = ci["rope_sin"].view(1, 1, hidden.shape[1], rotary_dim)
            q, k = _partial_rope(q, cos, sin), _partial_rope(k, cos, sin)
            if operation.endswith("decode_cache_update"):
                k = torch.cat([ci["prior_k"], k], dim=2)
                v = torch.cat([ci["prior_v"], v], dim=2)
            scores = torch.matmul(q, k.transpose(-1, -2)) * float(ci["attention_scale"])
            if not operation.endswith("decode_cache_update"):
                causal = torch.tril(
                    torch.ones(
                        q.shape[2], k.shape[2], device=q.device, dtype=torch.bool
                    )
                )
                scores = scores.masked_fill(
                    ~causal.view(1, 1, q.shape[2], k.shape[2]), float("-inf")
                )
            context = torch.matmul(torch.softmax(scores, dim=-1), v)
            branch = F.linear(
                context.transpose(1, 2).reshape_as(hidden), ci["o_weight"]
            )
            if operation.endswith("decode_cache_update"):
                return torch.cat(
                    [
                        branch.reshape(-1),
                        k.to(dtype).reshape(-1),
                        v.to(dtype).reshape(-1),
                    ]
                ).to(dtype)
            return branch.to(dtype)
        if is_plain_mha:
            normed = F.layer_norm(
                hidden,
                (hidden.shape[-1],),
                ci["norm_weight"],
                ci["norm_bias"],
                float(ci["norm_eps"]),
            )
        elif "qknorm" in operation:
            normed = hidden
        else:
            normed = _rms_norm(hidden, ci["norm_weight"], float(ci["norm_eps"]))
        heads, kv_heads = int(ci["heads"]), int(ci["kv_heads"])
        # Plain projected MHA has no Q/K norm tensor.  Infer its head geometry from
        # the exact projection tensor; Q/K norm variants retain their explicit
        # normalization-vector authority.
        uses_qk_norm = "qknorm" in operation or "output_gated" in operation
        dim = (
            ci["q_norm_weight"].numel()
            if uses_qk_norm
            else ci["q_weight"].shape[0] // heads
        )
        q = (
            F.linear(
                normed,
                ci["q_weight"],
                ci.get("q_bias"),
            )
            .view(hidden.shape[0], hidden.shape[1], heads, dim)
            .transpose(1, 2)
        )
        k = (
            F.linear(
                normed,
                ci["k_weight"],
                ci.get("k_bias"),
            )
            .view(hidden.shape[0], hidden.shape[1], kv_heads, dim)
            .transpose(1, 2)
        )
        v = (
            F.linear(
                normed,
                ci["v_weight"],
                ci.get("v_bias"),
            )
            .view(hidden.shape[0], hidden.shape[1], kv_heads, dim)
            .transpose(1, 2)
        )
        if uses_qk_norm:
            q = _rms_norm(q, ci["q_norm_weight"], float(ci["norm_eps"]))
            k = _rms_norm(k, ci["k_norm_weight"], float(ci["norm_eps"]))
        if "rope" in operation or "output_gated" in operation or "qknorm" in operation:
            rotary_dim = ci["rope_cos"].shape[-1]
            cos = ci["rope_cos"].view(1, 1, hidden.shape[1], rotary_dim)
            sin = ci["rope_sin"].view(1, 1, hidden.shape[1], rotary_dim)
            q, k = _partial_rope(q, cos, sin), _partial_rope(k, cos, sin)
        is_stateful_decode = (
            operation.endswith("_decode")
            or operation.endswith("_cache_update")
            or operation == "projected_mha_decode_cache_update_key_bias_free"
        )
        if is_stateful_decode:
            updated_k = torch.cat(
                [
                    ci["prior_k"],
                    k,
                ],
                dim=2,
            )
            updated_v = torch.cat(
                [
                    ci["prior_v"],
                    v,
                ],
                dim=2,
            )
        else:
            updated_k = k
            updated_v = v
        repeat = heads // kv_heads
        keys = updated_k.repeat_interleave(repeat, dim=1)
        values = updated_v.repeat_interleave(repeat, dim=1)
        if operation in {
            "projected_rope_separate_qkv_prefill",
            "projected_rope_separate_qkv_decode_cache_update",
        }:
            # These variants are sourced from final L3 implementations whose
            # attention boundary is fused SDPA.  Preserve the logical causal
            # GQA contract while avoiding the non-finite explicit FP16 score
            # matrix observed on the real shallow LongVILA activation.
            sdpa_arguments = {
                "is_causal": not is_stateful_decode,
                "scale": float(ci["attention_scale"]),
            }
            if q.device.type == "cuda":
                # Automatic SDPA selection can change after validating earlier
                # depth rows in the same process. On the reference GPU cuDNN is numerically
                # correct but not bitwise repeatable for the 50k-token
                # LongVILA decode cache. The final L3 boundary is fused SDPA;
                # pin its deterministic Flash implementation.
                from torch.nn.attention import SDPBackend, sdpa_kernel

                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    context = F.scaled_dot_product_attention(
                        q,
                        keys,
                        values,
                        **sdpa_arguments,
                    )
            else:
                context = F.scaled_dot_product_attention(
                    q,
                    keys,
                    values,
                    **sdpa_arguments,
                )
        else:
            scores = torch.matmul(q, keys.transpose(-1, -2)) * float(
                ci["attention_scale"]
            )
            if hidden.shape[1] > 1:
                causal = torch.tril(
                    torch.ones(
                        hidden.shape[1],
                        updated_k.shape[2],
                        device=hidden.device,
                        dtype=torch.bool,
                    ),
                    diagonal=updated_k.shape[2] - hidden.shape[1],
                )
                scores = scores.masked_fill(
                    ~causal.view(1, 1, hidden.shape[1], -1), float("-inf")
                )
            fp32_softmax = operation in {
                "output_gated_projected_gqa_prefill",
                "output_gated_projected_gqa_decode",
                "projected_nope_gqa_prefill",
                "projected_nope_gqa_decode",
                "projected_qknorm_gqa_prefill",
                "projected_qknorm_gqa_decode",
            }
            probabilities = (
                torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
                if fp32_softmax
                else torch.softmax(scores, dim=-1)
            )
            context = torch.matmul(probabilities, values)
        merged = context.transpose(1, 2).reshape(hidden.shape[0], hidden.shape[1], -1)
        if "output_gated" in operation:
            merged = merged * torch.sigmoid(F.linear(normed, ci["output_gate_weight"]))
        branch = F.linear(
            merged,
            ci["o_weight"],
            ci.get("o_bias"),
        )
        if "qknorm" in operation:
            branch = _rms_norm(branch, ci["branch_norm_weight"], float(ci["norm_eps"]))
        if is_stateful_decode:
            return torch.cat(
                [branch.reshape(-1), updated_k.reshape(-1), updated_v.reshape(-1)]
            ).to(dtype)
        return branch.to(dtype)
    raise ValueError(f"unsupported frozen pairwise operation: {operation}")
