# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared case metadata helpers for grading and public self-checks.

Activation selection uses the operator registry. Nested metadata projection
shares allow-lists between public specs and submission metadata; each caller
keeps its own top-level fields. This module does not load models or case data."""

from __future__ import annotations

from typing import Any


def activation_keys(meta: dict[str, Any]) -> tuple[str, ...] | None:
    """The ACTIVATION keys for this case's generator — the per-call fields refreshed between official
    calls while the operator/weight is held fixed (stated in the solver card). ``None`` means the
    whole input is refreshed; an empty tuple means an unknown generator."""
    from kacobench.operators import activation_keys_for_generator

    generator = meta.get("generator", "")
    keys = activation_keys_for_generator(generator)
    return keys


# ===========================================================================
# FAIL-CLOSED nested-projection core (shared sensitive boundary)
# ===========================================================================
# POSITIVE ALLOW-LIST (fail-closed): a projection is built by COPYING only allow-listed keys into a
# fresh dict — meta is never copied wholesale and then trimmed. Any key not named here is absent by
# construction, so a new/renamed nested oracle field a future change introduces is dropped by default
# (the cost: a new PUBLIC nested field must be added to an allow-list before it appears). Silence is
# safe. Shared by scripts/workspace/spec_projection.py and submission_meta (below) so spec.json AND submission_meta share ONE
# source of truth for the sensitive nested boundary (parameters / model_config / model_recipe /
# proxy_recipe / thresholds). Each consumer keeps its own TOP-LEVEL allow-list.

# thresholds{}: the PUBLIC quality gate (open-threshold policy — the gate VALUE is published; only the
# measured baseline it is compared against is secret, and that never lives here). Projected per-key so
# a future unknown threshold subkey can NEVER auto-leak on either side.
ALLOW_THRESHOLD_KEYS = (
    "output_cosine",
    "relative_l2",
    "relative_metric_error",
)

# parameters.model_config{} subkeys (L3). model_config.notes is the CONFIRMED ORACLE (measured
# accuracy + committed threshold in free text) and is deliberately ABSENT so it is dropped by
# construction; model_config.normalization is likewise absent (real preprocessing comes from the
# pinned HF processor).
ALLOW_MODEL_CONFIG_SUBKEYS = (
    "config_id",
    "model_family",
    "task",
    "architecture",
    "source_reference",
    "hidden_size",
    "intermediate_size",
    "num_layers",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "vocab_size",
    "max_position_embeddings",
    "norm_type",
    "norm_eps",
    "ffn_type",
    "position_encoding",
    "rope_theta",
    "rotary_fraction",
    "residual_layout",
    "attention_bias",
    "mlp_bias",
    "tie_word_embeddings",
    "torch_dtype",
    "total_ut_steps",
    "num_experts",
    "num_experts_per_tok",
    "num_classes",
    "num_labels",
    "image_size",
    "num_channels",
    "embedding_dim",
    "reduce_labels",
    "ignore_index",
    "sampling_rate",
    "timing_seconds",
    "blank_token_id",
    "wer_eps",
    "max_length",
    "num_mel_bins",
    "model_label_to_dataset_label",
)

# The generation policy is part of the public solution contract. Project it one level deeper instead
# of allow-listing the whole mapping, so a future private generation field cannot leak by default.
ALLOW_GENERATION_KEYS = ("max_new_tokens", "do_sample", "num_beams")

# model_recipe{} -> public checkpoint/tokenizer identity and loading options.
ALLOW_MODEL_RECIPE_KEYS = (
    "model",
    "revision",
    "dtype",
    "trust_remote_code",
    "weights_filename",
    "tokenizer",
    "tokenizer_revision",
)

# proxy_recipe{} (L3 calibration set): the PUBLIC train-split sample; fail-closed so a scored secret
# (split_seed, heldout_fraction) can never ride along even if a meta accidentally carries one.
ALLOW_PROXY_RECIPE_KEYS = ("max_examples", "dataset_recipe")
ALLOW_PROXY_DATASET_RECIPE_KEYS = (
    "task",
    "hf_id",
    "revision",
    "split",
    "config_name",
    "processing",
    "normalization",
    "carrier",
)


def project_allowed(source: Any, allowed: tuple[str, ...]) -> dict[str, Any]:
    """Copy only allow-listed keys into a fresh empty dict. Returns {} if source isn't a dict."""
    out: dict[str, Any] = {}
    if not isinstance(source, dict):
        return out
    for key in allowed:
        if key in source:
            out[key] = source[key]
    return out


def project_proxy_recipe(source: Any) -> dict[str, Any]:
    """Fail-closed projection of proxy_recipe: keep max_examples + a per-entry allow-listed
    dataset_recipe, dropping anything else (e.g. a stray split_seed) by construction."""
    out = project_allowed(source, ALLOW_PROXY_RECIPE_KEYS)
    if isinstance(out.get("dataset_recipe"), list):
        entries = []
        for entry in out["dataset_recipe"]:
            entries.append(project_allowed(entry, ALLOW_PROXY_DATASET_RECIPE_KEYS))
        out["dataset_recipe"] = entries
    return out


def project_parameters(params: Any, runner: str | None = None) -> dict[str, Any]:
    """Project parameters{}: allow-listed keys verbatim, model_config per-subkey.
    Everything else — the *_outlier_stride position keys, any outlier COUNT, and model_config.notes /
    normalization — is dropped by construction.

    ``runner`` selects the PER-OPERATOR public param slice (kacobench.operators): the allow-list is
    ``_COMMON_PARAM_KEYS ∪ that operator's public_param_keys``. When ``runner`` is None/unknown the
    full union across all operators is used, so callers with no runner in hand keep full coverage."""
    from kacobench.operators import public_param_keys_for_runner

    out: dict[str, Any] = {}
    if not isinstance(params, dict):
        return out
    allow = public_param_keys_for_runner(runner)
    for key in allow:
        if key in params:
            out[key] = params[key]
    if isinstance(params.get("model_config"), dict):
        model_config = project_allowed(
            params["model_config"], ALLOW_MODEL_CONFIG_SUBKEYS
        )
        if isinstance(params["model_config"].get("generation"), dict):
            model_config["generation"] = project_allowed(
                params["model_config"]["generation"], ALLOW_GENERATION_KEYS
            )
        out["model_config"] = model_config
    return out


# ===========================================================================
# Submission-facing meta view (scoring integrity)
# ===========================================================================
# The dict handed to the SOLUTION constructor/forward() is a FAIL-CLOSED positive-allow-list PROJECTION of the
# private meta.json — NOT a shallow denylist. A shallow top-level denylist that lets the whole
# ``parameters`` block through would still expose NESTED oracle fields: ``parameters.model_config.notes``
# (if present) is free text that can embed a measured baseline accuracy or
# threshold, and ``model_config.normalization`` likewise. So we project recursively, copying ONLY
# allow-listed keys into a fresh dict; anything not named — including a new nested oracle field a
# future change introduces — is absent by construction.
#
# The SENSITIVE NESTED BOUNDARY (parameters / model_config / model_recipe / proxy_recipe /
# thresholds) is shared with the public ``spec.json`` projector
# (``scripts/workspace/spec_projection.py``) in this module — ONE source of truth, so the two views
# can never drift on what nested material is secret. The TOP-LEVEL allow-list is this view's OWN:
# spec.json is answer-free-strict, whereas the submission view additionally keeps harmless top-level
# IDENTIFIERS (problem_id / case_id / family / track / failure_score / aggregation / score_weight /
# source) a legitimate constructor may read. Deliberately DENIED at top level: ``seed`` (regenerates
# the scored + recheck synthetic input offline), ``eval`` (the L3 scoring recipe — which examples get
# scored), ``split_seed`` / ``_threshold_status`` (scored provenance), and ``recipe`` / ``secondary``
# (input-provenance metadata — not needed by construction, so dropped fail-closed). The harness/oracle keep the FULL meta; only this
# submission-facing view is filtered. The real weights/params ride in ``case_input``, not here.
_SUBMISSION_ALLOW_TOPLEVEL = frozenset(
    {
        # projected (nested) — see submission_meta
        "parameters",
        "model_recipe",
        "proxy_recipe",
        # public scalars/flags copied verbatim
        "level",
        "input_kind",
        "quality_mode",
        "metric_direction",
        "runner",
        "generator",
        "operation",
        "reference_dtype",
        "thresholds",
        # harmless top-level IDENTIFIERS a constructor may read (not in spec.json's stricter top-level list)
        "problem_id",
        "case_id",
        "family",
        "track",
        "failure_score",
        "aggregation",
        "score_weight",
        "source",
    }
)


def submission_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Return the FAIL-CLOSED meta view safe to hand a submission's constructor/``forward()``.

    Positive allow-list: the result is built by copying ONLY the keys in
    :data:`_SUBMISSION_ALLOW_TOPLEVEL` (nested keys projected through the shared
    allow-lists above) into a fresh dict; the original ``meta`` (held by the
    harness/oracle) is never mutated or copied wholesale. Anything not named — ``seed``, ``eval``,
    ``split_seed``, ``_threshold_status``, ``recipe``, ``secondary``, AND every nested oracle field
    (``parameters.model_config.notes`` / ``normalization``, ``*_outlier_stride`` positions, any unknown
    ``thresholds`` subkey, …) — is absent by construction.

    ``proxy_recipe`` (the PUBLIC L3 train-split calibration set) IS allowed through, projected per its
    allow-list: it is the TRAIN split only, disjoint from the scored val/test rows, and never reveals a
    scored answer. The SCORING recipe lives in ``eval`` and stays denied. The sensitive nested boundary
    is shared with ``scripts/workspace/spec_projection.py`` via this module so the two views never
    drift; the top-level allow-list here is this view's own (keeps harmless identifiers spec.json omits).
    """
    out: dict[str, Any] = {}
    for key in _SUBMISSION_ALLOW_TOPLEVEL:
        if key not in meta:
            continue
        if key == "parameters":
            out[key] = project_parameters(meta[key], runner=meta.get("runner"))
        elif key == "model_recipe":
            out[key] = project_allowed(meta[key], ALLOW_MODEL_RECIPE_KEYS)
        elif key == "proxy_recipe":
            out[key] = project_proxy_recipe(meta[key])
        elif key == "thresholds":
            out[key] = project_allowed(meta[key], ALLOW_THRESHOLD_KEYS)
        else:
            out[key] = meta[key]
    return out


__all__ = [
    "activation_keys",
    "ALLOW_THRESHOLD_KEYS",
    "ALLOW_MODEL_CONFIG_SUBKEYS",
    "ALLOW_MODEL_RECIPE_KEYS",
    "ALLOW_PROXY_RECIPE_KEYS",
    "ALLOW_PROXY_DATASET_RECIPE_KEYS",
    "project_allowed",
    "project_proxy_recipe",
    "project_parameters",
    "submission_meta",
]
