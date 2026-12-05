# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Route case metadata to input builders and reference implementations.

L1 inputs use the declared generator; L2 inputs use their prepared packages and
``torch_ref`` resolves their bound reference oracle. L3 routes select model
builders and task samples."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any

import torch

from kacobench.evaluation.checkpoint import (
    ModelRecipe,
    load_language_model,
    load_ssm_model,
)
from kacobench.inputs.l3.datasets import (
    DatasetRecipe,
    load_examples,
)
from kacobench.evaluation.l2.oracles import reference_dtype
from kacobench.evaluation.l2 import operator_bindings


# ---------------------------------------------------------------------------
# input construction (synthetic base + optional real-slice overlay)
# ---------------------------------------------------------------------------


def build_input(
    meta: dict[str, Any], root: str | Path, *, device: str = "cpu"
) -> dict[str, Any]:
    """Build the case input dict for a formal L1 case or an L3 task case.

    Formal L2 cases have no single implicit input: their graders load the declared panels. For the
    L3 real-task path (``real_checkpoint`` + ``task_accuracy``) this delegates to
    :func:`build_task_input` so the single central ``build_input`` entry point is uniform — the
    caller never needs to know it loads a real checkpoint instead of a synthetic base.
    """
    root = Path(root)
    if meta.get("artifact_kind") == "kaco_l1_case":
        # Every formal schema-v3 L1 case uses the one public Case generator.
        from kacobench.inputs.l1.case_generator import materialize_case_input

        return materialize_case_input(meta, int(meta.get("seed", 0)), device=device)

    if is_task_accuracy(meta):
        # Data-driven L3 dispatch: the operator registry resolves the family from model_config.task
        # (fail-closed on an unknown task) and the family's single declaration in
        # kacobench.evaluation.l3.families names its prototype builder.
        from kacobench.evaluation.l3.families import l3_family_for

        return l3_family_for(meta).fn("build_case_input")(meta, root, device=device)

    if meta.get("formal_input_panel") is not None:
        raise ValueError(
            "formal L2 cases have no implicit compatibility input; select every declared "
            "source/depth through the formal panel grader"
        )
    raise ValueError("L1/L2 case requires a formal input definition")


# ---------------------------------------------------------------------------
# real-checkpoint task prototype (L3 real-task path)
# ---------------------------------------------------------------------------
def is_task_accuracy(meta: dict[str, Any]) -> bool:
    """Route key for the real-task path: a real checkpoint judged by downstream accuracy.
    Absent/false -> the L1/L2 tensor cases keep the tensor_cosine else-branch untouched."""
    return (
        meta.get("input_kind") == "real_checkpoint"
        and meta.get("quality_mode") == "task_accuracy"
    )


def build_task_input(
    meta: dict[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    """Build the PROTOTYPE forward dict for a real-checkpoint dense causal-LM case (the
    ``case_input`` handed to the ``SOLUTION`` constructor). Like the SSM/vision prototypes
    the key is ``module`` — the live HF ``nn.Module`` whose ``module(input_ids).logits``
    IS the reference forward. ``input_ids`` is a shape-only [1,1] placeholder; the eval loop swaps in
    each example's real token batch, sharing the module. ``phase`` / ``kv_len`` are carried so the
    decode-timing path can frame a genuine 1-token step against HF's ``past_key_values``. Raises
    ``CheckpointMissing`` offline.

    ``allow_download=False`` restricts loading to the gitignored cache (so a wiring check
    never triggers a multi-hundred-MB download — uncached -> ``CheckpointMissing``).
    """
    params = meta.get("parameters") or {}
    model_config = params.get("model_config")
    if not isinstance(model_config, dict) or not model_config:
        raise ValueError("real_checkpoint case requires parameters.model_config")
    recipe = ModelRecipe.from_mapping(meta.get("model_recipe") or {})
    dtype = reference_dtype(meta.get("reference_dtype", "fp32"))

    module = load_language_model(recipe, device=device, allow_download=allow_download)
    phase = str(params.get("phase", "prefill"))
    placeholder_ids = torch.zeros((1, 1), dtype=torch.long, device=device)
    return {
        "input_ids": placeholder_ids,  # shape-only; eval loop swaps in real token batches
        "module": module,  # live nn.Module — the reference forward
        "phase": phase,
        "kv_len": int(params.get("kv_len", 0)),
        "model_config": model_config,
        "model_kind": "causal_lm",
        "_dtype": dtype,
    }


def build_generation_task_input(
    meta: dict[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    """Build the PROTOTYPE forward dict for an L3 GENERATION case (``model.generate`` scored on
    exact-match). Dataset-agnostic: the dataset/prompt differences live entirely in the eval closure,
    not here. Like the dense-LM prototype (:func:`build_task_input`) the key is
    ``module`` (a live ``AutoModelForCausalLM`` whose ``.generate`` IS the reference), but the timed
    unit is a full autoregressive generation, not a single ``.logits`` forward. ``gen_kwargs`` carries
    the SHARED, deterministic decode policy (greedy, fixed ``max_new_tokens``) so the baseline and the
    candidate generate under identical settings — the decode policy is part of the PROBLEM, not the
    solution (the SOLUTION is free to make ``.generate`` faster however it likes). ``input_ids`` is a
    shape-only placeholder; the eval loop swaps in each example's real prompt. Raises
    ``CheckpointMissing`` offline (``allow_download=False`` restricts to the gitignored cache)."""
    params = meta.get("parameters") or {}
    model_config = params.get("model_config")
    if not isinstance(model_config, dict) or not model_config:
        raise ValueError("real_checkpoint case requires parameters.model_config")
    recipe = ModelRecipe.from_mapping(meta.get("model_recipe") or {})
    dtype = reference_dtype(meta.get("reference_dtype", "bf16"))
    gen = model_config.get("generation") or {}
    phase = str(params.get("phase", "generate"))
    phase_protocol = params.get("phase_protocol")
    if phase == "joint" and (
        phase_protocol != "autoregressive_joint_v1"
        or params.get("state_adapter") is not None
    ):
        raise ValueError(
            "joint generation requires autoregressive_joint_v1 and candidate-private state"
        )

    # Some exact BF16 generation checkpoints can select different last-bit
    # results in separate CUDA processes.  Greedy generation then amplifies a
    # near-tie into different continuations.  The evaluator/worker boundary is
    # mandatory, so make the affected exact runtimes deterministic on BOTH
    # sides before the first CUDA model operation.  This changes neither
    # checkpoint, dtype, decoding policy nor tensor geometry; it only
    # constrains CUDA algorithm selection.
    granite_deterministic = (
        recipe.model == "ibm-granite/granite-4.0-h-350m"
        and model_config.get("config_id") == "granite_4_h_350m"
    )
    qwen_1_8b_deterministic = (
        recipe.model == "Qwen/Qwen-1_8B"
        and recipe.revision == "fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"
        and model_config.get("config_id") == "qwen_1_8b"
    )
    if granite_deterministic or qwen_1_8b_deterministic:
        import os

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        if qwen_1_8b_deterministic:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")

    module = load_language_model(recipe, device=device, allow_download=allow_download)
    # Tokenizers may report only their base vocabulary while the model legitimately generates
    # added special-token ids (Qwen3.5 is one such case).  Bind the carrier/verifier limit to the
    # actual output embedding width, which is the set of ids the loaded checkpoint can emit.
    runtime_model_config = dict(model_config)
    output_embeddings = module.get_output_embeddings()
    output_vocab_size = getattr(output_embeddings, "out_features", None)
    if not isinstance(output_vocab_size, int) or output_vocab_size <= 0:
        output_vocab_size = getattr(module.config, "vocab_size", None)
    if isinstance(output_vocab_size, int) and output_vocab_size > 0:
        runtime_model_config["vocab_size"] = output_vocab_size
    placeholder_ids = torch.zeros((1, 1), dtype=torch.long, device=device)
    return {
        "input_ids": placeholder_ids,  # shape-only; eval loop swaps in each example's prompt
        "module": module,  # live nn.Module — the reference .generate forward
        "gen_kwargs": {  # SHARED greedy decode policy (part of the problem)
            "max_new_tokens": int(gen.get("max_new_tokens", 256)),
            "do_sample": bool(gen.get("do_sample", False)),
            "num_beams": int(gen.get("num_beams", 1)),
        },
        # Some frozen generation tasks score ordinary greedy generation but declare a distinct
        # public timing phase (T2-1 prefill/decode).  The isolated worker rebuilds this prototype
        # from sanitized meta, so retain these non-secret phase controls; otherwise it silently
        # falls through to full generation during a phase-timing probe.
        "phase": phase,
        "kv_len": int(params.get("kv_len", 0)),
        "phase_protocol": phase_protocol,
        "state_adapter": params.get("state_adapter"),
        # Optional scored-panel micro-batch cap.  This is a public runner
        # geometry control (not a data-selection knob): candidate and pristine
        # baseline use the same stable source-order chunks, so the task,
        # prompts, decode policy, and trusted metric remain unchanged.
        **(
            {"panel_batch_size": int(params["panel_batch_size"])}
            if params.get("panel_batch_size") is not None
            else {}
        ),
        "model_config": runtime_model_config,
        "model_kind": "generate",
        "_dtype": dtype,
    }


def build_ssm_task_input(
    meta: dict[str, Any],
    root: str | Path,
    *,
    device: str = "cpu",
    allow_download: bool = True,
) -> dict[str, Any]:
    """Build the PROTOTYPE forward dict for a real-checkpoint state-space (Mamba) causal-LM case (the
    ``case_input`` handed to the ``SOLUTION`` constructor). Like the dense-LM and vision prototypes,
    the key is ``module`` — the live ``nn.Module`` whose ``module(input_ids).logits`` IS
    the reference forward. ``input_ids`` is a
    shape-only [1,1] placeholder; the eval loop swaps in each example's real token batch, sharing the
    module. Raises ``CheckpointMissing`` offline.

    ``allow_download=False`` restricts loading to the gitignored cache so a wiring check never
    triggers a multi-GB download (uncached -> ``CheckpointMissing``)."""
    params = meta.get("parameters") or {}
    model_config = params.get("model_config")
    if not isinstance(model_config, dict) or not model_config:
        raise ValueError("real_checkpoint SSM case requires parameters.model_config")
    recipe = ModelRecipe.from_mapping(meta.get("model_recipe") or {})
    dtype = reference_dtype(meta.get("reference_dtype", "fp32"))

    module = load_ssm_model(recipe, device=device, allow_download=allow_download)
    placeholder_ids = torch.zeros((1, 1), dtype=torch.long, device=device)
    return {
        "input_ids": placeholder_ids,  # shape-only; eval loop swaps in real token batches
        "module": module,  # live nn.Module — the reference forward
        "model_kind": "native_mamba_ssm",
        "_dtype": dtype,
    }


def load_eval_examples(
    meta: dict[str, Any],
    *,
    max_examples: int | None = None,
    allow_download: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Load every task's processed examples for a real-checkpoint case, keyed by task name.
    ``max_examples`` (CLI/meta override) caps each task. ``allow_download=False`` restricts to the
    gitignored cache. Raises ``DatasetMissing`` offline."""
    from kacobench.evaluation.l3.families import l3_family_for

    ev = meta.get("eval") or {}
    final_panel = ev.get("final_panel") or {}
    if max_examples is None and final_panel.get("loader_max_examples") is not None:
        max_examples = int(final_panel["loader_max_examples"])
    family = l3_family_for(meta)
    if family.load_examples is not None:
        # The family's own loader (declared in kacobench.evaluation.l3.families).
        loader = family.fn("load_examples")
        if family.loader_allow_download:
            return loader(
                meta, max_examples=max_examples, allow_download=allow_download
            )
        return loader(meta, max_examples=max_examples)
    # Generic dataset_recipe loader (dense LM / SSM multiple-choice tasks).
    cap = max_examples if max_examples is not None else ev.get("max_examples")
    selection_by_task = final_panel.get("selection_by_task") or {}
    out: dict[str, list[dict[str, Any]]] = {}
    for rec in ev.get("dataset_recipe") or []:
        recipe = DatasetRecipe.from_mapping(rec)
        task_cap = cap if cap is not None else selection_by_task.get(recipe.task)
        out[recipe.task] = load_examples(
            recipe, max_examples=task_cap, allow_download=allow_download
        )
    return out


def eval_protocol(meta: dict[str, Any]) -> dict[str, Any]:
    """The ``eval`` block: tasks, per-task normalization, protocol, split seed/fraction."""
    return meta.get("eval") or {}


def new_runtime_secret_seed() -> int:
    """A fresh, unpredictable per-run seed for evaluator-held timing inputs.

    Generated from the OS CSPRNG (``secrets``) so it cannot be reproduced offline, and held
    ONLY by the harness — it is NEVER placed into ``case_context``/meta (see
    :func:`kacobench.case_spec.submission_meta`), so a constructor cannot reproduce it from public metadata.
    Bounded to a torch-Generator-safe non-negative 63-bit range.
    """
    return secrets.randbelow(2**63 - 1)


# ---------------------------------------------------------------------------
# baseline reduction (runner, generator, operation) -> one comparison tensor
# ---------------------------------------------------------------------------
def torch_ref(meta: dict[str, Any], case_input: dict[str, Any]) -> torch.Tensor:
    runner = meta["runner"]
    dtype = reference_dtype(meta.get("reference_dtype", "bf16"))
    _oracle = operator_bindings.oracle_for(meta)
    if _oracle is not None:
        return _oracle(meta, case_input, dtype)
    raise ValueError(f"unknown runner: {runner!r}")
