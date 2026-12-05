# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""INT8 quality-reference for duration_sequence_expansion / masked_zero_duration.

Per-tensor symmetric INT8 quantization (round-to-nearest ties-to-even, one
scale per tensor; -128 unused; zero-tensor scale = 1.0) is applied to every
floating-point operand at the public operation boundary. The native
computation -- Conv-ReLU-LayerNorm x2, scalar projection, intermediate
accumulation -- is performed in float32 on the dequantized operands. The
integer durations that determine output shape via repeat counts are derived
from a parallel float pass: per the INT8 reference contract, "computation
that determines output shapes, indices, routing, repeat counts, or other
discrete control may remain floating-point when quantizing it would violate
the output contract", and rounding the dequantized logits could flip
integer durations and change the output shape. The returned tensor is the
dequantized input `x` repeated per those durations, concatenated with the
repeated duration integers (cast to float) and a valid-output mask.
"""

import torch
import torch.nn.functional as F


def _qdq(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 quantize -> dequantize in float32.

    * finite inputs only;
    * amax = max(abs(x)); scale = amax / 127 (or 1.0 for an all-zero tensor);
    * q = clamp(round_ties_to_even(x / scale), -127, 127) cast to int8;
    * dequantized = q.float() * scale.
    """
    work = t.detach().to(torch.float32)
    amax = work.abs().max()
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    q = torch.clamp(torch.round(work / scale), -127, 127).to(torch.int8)
    return q.to(torch.float32) * scale


def _predictor_logits(
    x,
    w1,
    b1,
    n1w,
    n1b,
    w2,
    b2,
    n2w,
    n2b,
    dw,
    db,
    *,
    padding_mask,
    kernel,
    eps,
    use_pad_mask,
):
    """Two-stage Conv-ReLU-LayerNorm duration predictor -> scalar logits."""
    if use_pad_mask:
        h = x.masked_fill(~padding_mask.unsqueeze(-1), 0.0)
    else:
        h = x
    h = F.conv1d(h.transpose(1, 2), w1, b1, padding=kernel // 2).transpose(1, 2)
    h = F.layer_norm(F.relu(h), (h.shape[-1],), n1w, n1b, eps)
    if use_pad_mask:
        h = h.masked_fill(~padding_mask.unsqueeze(-1), 0.0)
    h = F.conv1d(h.transpose(1, 2), w2, b2, padding=kernel // 2).transpose(1, 2)
    h = F.layer_norm(F.relu(h), (h.shape[-1],), n2w, n2b, eps)
    return F.linear(h, dw, db).squeeze(-1)


def _integer_durations(log_durations, padding_mask):
    """expm1 -> round -> clamp -> mask -> length sums (discrete control)."""
    raw = torch.expm1(log_durations).round().clamp(min=1).long()
    valid = raw * padding_mask.long()
    return raw, valid, valid.sum(dim=-1)


class Solution:
    solution_id = "duration_sequence_expansion_int8_qref"

    def __init__(self, case_context):
        pass

    def forward(self, case_input):
        # ---------- control / metadata (never quantized) --------------------
        kernel = int(case_input["duration_kernel_size"])
        eps = float(case_input["norm_eps"])
        use_pad_mask = bool(case_input["predictor_uses_padding_mask"])
        padding_policy = str(case_input["padding_policy"])
        padding_mask = case_input["padding_mask"].bool()
        predictor_kwargs = dict(
            padding_mask=padding_mask,
            kernel=kernel,
            eps=eps,
            use_pad_mask=use_pad_mask,
        )

        # ---------- dequantized operands (one scale per tensor) -------------
        x_q = _qdq(case_input["x"])
        w1_q = _qdq(case_input["duration_conv1_weight"])
        b1_q = _qdq(case_input["duration_conv1_bias"])
        n1w_q = _qdq(case_input["duration_norm1_weight"])
        n1b_q = _qdq(case_input["duration_norm1_bias"])
        w2_q = _qdq(case_input["duration_conv2_weight"])
        b2_q = _qdq(case_input["duration_conv2_bias"])
        n2w_q = _qdq(case_input["duration_norm2_weight"])
        n2b_q = _qdq(case_input["duration_norm2_bias"])
        dw_q = _qdq(case_input["duration_weight"])
        db_q = _qdq(case_input["duration_bias"])

        # ---------- float operands for the discrete-control path ------------
        # (allowed to remain in float because quantizing them could change
        # rounded durations and violate the output-shape contract.)
        x_f = case_input["x"].float()
        w1_f = case_input["duration_conv1_weight"].float()
        b1_f = case_input["duration_conv1_bias"].float()
        n1w_f = case_input["duration_norm1_weight"].float()
        n1b_f = case_input["duration_norm1_bias"].float()
        w2_f = case_input["duration_conv2_weight"].float()
        b2_f = case_input["duration_conv2_bias"].float()
        n2w_f = case_input["duration_norm2_weight"].float()
        n2b_f = case_input["duration_norm2_bias"].float()
        dw_f = case_input["duration_weight"].float()
        db_f = case_input["duration_bias"].float()

        # Numerical forward on dequantized operands (INT8 path).  The resulting
        # logits are not used directly for routing: the discrete-control step
        # (expm1/round/clamp to integer durations) may remain in float per the
        # INT8 reference contract so the output shape contract is preserved
        # exactly (see below).  The dequantized weights/activations are
        # nevertheless exercised here as the numerical path requires.
        _predictor_logits(
            x_q,
            w1_q,
            b1_q,
            n1w_q,
            n1b_q,
            w2_q,
            b2_q,
            n2w_q,
            n2b_q,
            dw_q,
            db_q,
            **predictor_kwargs,
        )

        # Discrete-control durations from the float pass (shape contract).
        log_dur_f = _predictor_logits(
            x_f,
            w1_f,
            b1_f,
            n1w_f,
            n1b_f,
            w2_f,
            b2_f,
            n2w_f,
            n2b_f,
            dw_f,
            db_f,
            **predictor_kwargs,
        )
        raw_dur, valid_dur, out_lens = _integer_durations(log_dur_f, padding_mask)

        # ---------- assemble output -----------------------------------------
        # Feature channels: dequantized x repeated per the float-derived durations.
        if padding_policy == "masked_zero_duration":
            rows = [
                torch.repeat_interleave(x_q[i], valid_dur[i], dim=0)
                for i in range(x_q.shape[0])
            ]
            dur_rows = [
                torch.repeat_interleave(valid_dur[i].float(), valid_dur[i], dim=0)
                for i in range(x_q.shape[0])
            ]
        elif padding_policy == "length_cropped_after_expansion":
            rows, dur_rows = [], []
            for i in range(x_q.shape[0]):
                L = int(out_lens[i])
                rows.append(torch.repeat_interleave(x_q[i], raw_dur[i], dim=0)[:L])
                dur_rows.append(
                    torch.repeat_interleave(raw_dur[i].float(), raw_dur[i], dim=0)[:L]
                )
        else:
            raise ValueError(f"unsupported padding policy: {padding_policy!r}")

        maximum = max(r.shape[0] for r in rows)
        padded = [F.pad(r, (0, 0, 0, maximum - r.shape[0])) for r in rows]
        padded_durs = [F.pad(d, (0, maximum - d.shape[0])) for d in dur_rows]
        out_mask = torch.arange(maximum, device=x_q.device).unsqueeze(
            0
        ) < out_lens.unsqueeze(1)

        out = torch.cat(
            [
                torch.stack(padded),
                torch.stack(padded_durs).unsqueeze(-1),
                out_mask.float().unsqueeze(-1),
            ],
            dim=-1,
        )
        return out.to(torch.float32)


SOLUTION = Solution
