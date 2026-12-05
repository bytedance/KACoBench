# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare L3 timing inputs for formal grading and public self-checks."""

from __future__ import annotations


def _representative_batch(scored_by_task, tokenizer, case_input, *, device: str):
    """Build a single representative token batch [1, S] for timing: the first scored example's
    context+first-choice (MC) / prefix+continuation (protein) / prompt. Falls back to the
    prototype's placeholder ids if no examples are present."""
    import torch

    from kacobench.evaluation.l3.eval_tasks import _encode_pair, _tok_encode

    for _task, examples in scored_by_task.items():
        if not examples:
            continue
        ex = examples[0]
        if "choices" in ex:
            ctx, cont = _encode_pair(tokenizer, ex["context"], " " + ex["choices"][0])
            ids = ctx + cont
        elif "prefix" in ex and "continuation" in ex:
            from kacobench.evaluation.l3.frozen_likelihood import (
                _encode_pair as protein_pair,
            )

            _, ids = protein_pair(tokenizer, ex["prefix"], ex["continuation"])
        elif "prompt" in ex:
            ids = _tok_encode(tokenizer, ex["prompt"])[:512]
        else:
            continue
        if ids:
            return torch.tensor([ids], dtype=torch.long, device=device)
    return case_input["input_ids"].to(device)


def prepare_public_text_timing_inputs(by_task, helper, case_input, *, family, device):
    """First three public input units, without retaining the model or labels.

    Match the existing task tokenization. ESM-1v units are whole assay groups;
    choice-likelihood timing uses context plus the first choice, like grading.
    """
    examples = [row for rows in by_task.values() for row in rows]
    if family == "protein_dms":
        from kacobench.evaluation.l3.protein_formal import _esm1v_batch, _group_assays

        return [
            _esm1v_batch(group, device=device) for group in _group_assays(examples)[:3]
        ]
    if family in {"frozen_text_generation", "lambada_generation"}:
        from kacobench.evaluation.l3.frozen_text_generation import generation_prompt
        from kacobench.evaluation.l3.l3_eval import ensure_generation_pad_token

        ensure_generation_pad_token(helper)
        prepared = []
        for row in examples[:3]:
            prompt = (
                row["context"]
                if family == "lambada_generation"
                else generation_prompt(row, helper)
            )
            encoded = helper(
                [prompt], return_tensors="pt", padding=True, padding_side="left"
            )
            prepared.append(
                {
                    key: encoded[key].to(device).contiguous()
                    for key in ("input_ids", "attention_mask")
                }
            )
        return prepared
    return [
        {
            "input_ids": _representative_batch(
                {"public": [row]},
                helper,
                case_input,
                device=device,
            )
        }
        for row in examples[:3]
    ]


def prepare_public_fixture_timing_inputs(panel, helper, case_input, *, device):
    """Prepare three public units using the quality path's input preprocessing."""
    kind = panel["kind"]
    examples = [row for rows in panel["by_task"].values() for row in rows]
    if kind == "bge":
        from kacobench.evaluation.l3.retrieval_rerank import _pair_batch

        pairs = examples[0].pairs
        batch = int(case_input["batch_size"])
        return [
            _pair_batch(
                helper,
                pairs[start : start + batch],
                max_length=int(case_input["max_length"]),
                device=device,
            )
            for start in range(0, min(len(pairs), 3 * batch), batch)
        ]
    if kind in {"dinov2", "pcam", "dnabert"}:
        examples = [row for row in examples if row["role"] == "test"]
    prepared = []
    for row in examples[:3]:
        if kind == "whisper":
            from kacobench.evaluation.l3.whisper_asr_formal import _prepared_audio

            tensors = _prepared_audio(
                row,
                helper,
                device=device,
                feature_size=int(case_input["feature_size"]),
                dtype=case_input["_dtype"],
            )
        elif kind == "seamless":
            from kacobench.evaluation.l3.seamless_s2st_formal import (
                prepare_seamless_s2st_tensors,
            )

            tensors = prepare_seamless_s2st_tensors(
                row, helper, case_input, device=device
            )
        elif kind == "voxtral":
            from kacobench.evaluation.l3.voxtral_mmau_formal import (
                prepare_voxtral_mmau_tensors,
            )

            tensors = prepare_voxtral_mmau_tensors(
                row, helper, case_input, device=device
            )
        elif kind == "kosmos2":
            from kacobench.evaluation.l3.kosmos2_caption_formal import (
                prepare_kosmos2_caption_tensors,
            )

            tensors = prepare_kosmos2_caption_tensors(
                row, helper, case_input, device=device
            )
        elif kind == "dinov2":
            from kacobench.evaluation.l3.frozen_image_knn_formal import _pixel_values

            tensors = {"pixel_values": _pixel_values(row, helper, device=device)}
        elif kind == "pcam":
            from kacobench.evaluation.l3.frozen_image_knn_formal import _path_pixels

            tensors = {
                "pixel_values": _path_pixels(
                    row, helper, device=device, dtype=case_input["_dtype"]
                )
            }
        elif kind == "dnabert":
            from kacobench.evaluation.l3.frozen_sequence_knn_formal import (
                sequence_input_tensors,
            )

            tensors = sequence_input_tensors(row, helper, device=device)
        elif kind == "graphormer":
            from kacobench.evaluation.l3.graph_property_formal import graph_batch

            tensors = graph_batch([row], device=device)
        elif kind == "stable_diffusion":
            from kacobench.evaluation.l3.stable_diffusion_clipscore_formal import (
                prepare_stable_diffusion_tensors,
            )

            tensors = prepare_stable_diffusion_tensors(row, device=device)
        else:
            raise ValueError(f"unsupported public timing fixture: {kind}")
        prepared.append(tensors)
    return prepared
