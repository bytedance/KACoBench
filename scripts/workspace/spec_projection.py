#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""spec_projection.py — the FAIL-CLOSED positive-allow-list meta.json -> spec.json projector.

A KACoBench case folder co-locates the PUBLIC problem card (card.md) next to PRIVATE oracle /
answer files — chief among them meta.json, which holds seeds, the fixture/eval recipe, committed
answer statistics, and (for L3) free-text notes that embed the measured baseline accuracy. A solver
sandbox must never receive any of THAT measured answer material.

`spec.json` is the public, answer-free projection of meta.json that the solver IS allowed to read.
For materialized L1/L2 workspaces it contains only runtime routing, the operation/format/shape
contract, reference dtype, and public quality thresholds. Numerical distributions and construction
details live only in the already-materialized proxy artifact. L3 uses the narrower nested
projection needed to construct its public evaluation protocol.

FAIL-CLOSED CONTRACT
--------------------
This projector is a POSITIVE ALLOW-LIST. We build the result by COPYING only explicitly
allow-listed keys out of `meta` into a fresh empty dict. We NEVER copy `meta` and then delete the
sensitive parts — that is fail-OPEN: any new/renamed meta field a future change introduces would
leak by default until someone remembered to add it to a denylist. Here, by construction, ANY key
that is not named in an allow-list is simply absent from the output. A new sensitive field added
upstream is dropped automatically; the cost is that a new *public* field must be added to an
allow-list before it appears in spec.json. That trade-off is intentional: silence is safe.

The projection is applied recursively at several places, each its own allow-list:
  * top level                         -> ALLOW_TOPLEVEL
  * parameters{}                      -> kacobench.operators per-runner public param keys
  * parameters.model_config{} (L3)    -> ALLOW_MODEL_CONFIG_SUBKEYS
  * model_recipe{}                    -> ALLOW_MODEL_RECIPE_KEYS

MATERIALIZED L1/L2 POLICY
-------------------------
Every L1/L2 handoff ships one fixed ``proxy_input.pt`` built author-side from a stable,
case-specific seed. ``self_check.py`` loads that artifact and never regenerates it. Consequently the
spec must not publish the seed, generator, distribution, sparsity pattern, spectrum, population, or
checkpoint/fixture provenance. A solver may inspect the supplied realization; the prose and machine
spec do not volunteer those discoverable numerical properties.

L3 NESTED ALLOW-LISTS
---------------------
The nested allow-lists below are used for L3 cases that construct a public evaluation protocol at
self-check time. They are not used for materialized L1/L2 specs.

L3 model_config.notes is a CONFIRMED ORACLE
-------------------------------------------
L3 ``model_config.notes`` may embed measured reference results or author-only review state. That
field MUST
NOT reach a solver under any circumstance. Because this projector is a positive allow-list, the
defense is simply that `notes` is not in ALLOW_MODEL_CONFIG_SUBKEYS, so it is dropped by
construction. model_config.normalization is likewise dropped (the authoritative preprocessing comes
from the pinned HF processor, not from advisory numbers in meta).

DROPPED BY CONSTRUCTION (NOT a denylist — these are simply not allow-listed)
---------------------------------------------------------------------------
For materialized L1/L2, the most sensitive omitted fields include generator/input_kind and every
numerical distribution, profile, sparsity, rank/spectrum, outlier, population, provenance, and seed
field. More generally omitted fields include scoring controls; failure_score; aggregation;
score_weight; secondary; _threshold_status; the entire `recipe` block (fixture roles/seeds); the
entire `eval` block (split_seed, heldout_fraction, tasks, protocol, max_examples, dataset_recipe);
case_id; input_id; family; track; source; fingerprint; and the
outlier *stride* position keys. None of these is enumerated below — they vanish because they are
absent from every allow-list.

PROXY CALIBRATION SET (the one eval-related thing that IS published)
-------------------------------------------------------------------
``proxy_recipe`` is allow-listed and reaches spec.json: it is the PUBLIC train-split calibration
sample (recipe only, never data) the agent may load in __init__() to tune a
co-design scheme. It is projected fail-closed (``project_proxy_recipe`` → ALLOW_PROXY_RECIPE_KEYS),
so a scored secret (split_seed, heldout_fraction) can never ride along even if a meta carries one.
The SCORING ``eval`` block (val/test recipe) stays dropped. Do not confuse this calibration proxy
with the tensor self-check "random proxy" elsewhere in the toolkit — unrelated.

Pure stdlib, no torch, no side effects on import.
"""

from __future__ import annotations

from typing import Any

from scripts.workspace.handoff_projection import project_l12_parameters

# ---------------------------------------------------------------------------
# Allow-lists. A key absent from the relevant list is dropped by construction.
# ---------------------------------------------------------------------------

# Top-level keys copied verbatim if present (parameters / model_recipe are projected, not copied).
# ``thresholds`` is the PUBLIC quality gate (open-threshold policy): the L3
# ``relative_metric_error`` value and the L1/L2 ``output_cosine`` / ``relative_l2`` gates are all
# published openly, so they pass through. The measured BASELINES that the gate is compared against
# never live in ``thresholds`` (they are in model_config.notes, which is dropped by construction).
ALLOW_TOPLEVEL = (
    "level",
    "input_kind",
    "quality_mode",
    "metric_direction",
    "runner",
    "generator",
    "operation",
    "reference_dtype",
    "thresholds",
    "parameters",
    "model_recipe",
    "proxy_recipe",
)

# The SENSITIVE nested-projection core (allow-lists + project_*) is shared with
# kacobench.case_spec.submission_meta (same module) — ONE source of truth for what
# nested material is secret, so the public spec.json projector and the submission-facing meta view
# can never drift. ALLOW_TOPLEVEL (above) + project_meta_to_spec (below) stay HERE: the top-level
# projection is spec.json's own (answer-free-strict), distinct from submission_meta's top-level list.
# The moved names are re-imported so existing importers of scripts.workspace.spec_projection keep
# working — one source of truth, same names.
from kacobench.case_spec import (  # noqa: E402,F401
    ALLOW_THRESHOLD_KEYS,
    ALLOW_MODEL_CONFIG_SUBKEYS,
    ALLOW_MODEL_RECIPE_KEYS,
    ALLOW_PROXY_RECIPE_KEYS,
    ALLOW_PROXY_DATASET_RECIPE_KEYS,
    project_allowed,
    project_parameters,
    project_proxy_recipe,
)

from kacobench.caseio import DEFAULT_RELATIVE_METRIC_ERROR  # noqa: E402


def project_meta_to_spec(meta: dict) -> dict:
    """Project a private meta.json dict into a public, answer-free spec.json dict.

    FAIL-CLOSED positive allow-list: the result is built by copying ONLY allow-listed keys
    into a fresh dict; `meta` is never mutated and is never copied wholesale, so any key not named
    in an allow-list is absent from the output by construction.

    Args:
        meta: the parsed contents of a case folder's private meta.json.

    Returns:
        a new dict suitable to serialize as the public spec.json.
    """
    spec: dict[str, Any] = {}
    if not isinstance(meta, dict):
        return spec

    if meta.get("artifact_kind") == "kaco_l1_case":
        # These are exactly the public fields passed to the formal L1 candidate
        # worker by kacobench/evaluation/grading/l1_grader.py.  Generator bindings, resolved
        # materialization, distributions, seeds, provenance, and references
        # remain absent by construction.
        for key in (
            "schema_version",
            "artifact_kind",
            "level",
            "family",
            "problem_id",
            "case_id",
            "semantic_role",
            "public_operation",
            "tensor_boundary",
            "dtype",
            "shape",
            "operand_visibility",
        ):
            if key in meta:
                spec[key] = meta[key]
        return spec

    # Materialized L1/L2 self-checks load a fixed proxy input, so they need no
    # generator/distribution metadata to rebuild the public correctness input.
    if str(meta.get("level", "")).lower() in {"l1", "l2"}:
        for key in ("level", "quality_mode", "runner", "operation", "reference_dtype"):
            if key in meta:
                spec[key] = meta[key]
        if "thresholds" in meta:
            spec["thresholds"] = project_allowed(
                meta["thresholds"], ALLOW_THRESHOLD_KEYS
            )
        spec["parameters"] = project_l12_parameters(meta)
        return spec

    for key in ALLOW_TOPLEVEL:
        if key not in meta:
            continue
        if key == "parameters":
            spec[key] = project_parameters(meta[key], runner=meta.get("runner"))
        elif key == "model_recipe":
            spec[key] = project_allowed(meta[key], ALLOW_MODEL_RECIPE_KEYS)
        elif key == "proxy_recipe":
            spec[key] = project_proxy_recipe(meta[key])
        elif key == "thresholds":
            # Project per-key (fail-closed): a future unknown thresholds subkey can never auto-leak.
            # The allow-listed keys (output_cosine / relative_l2 / relative_metric_error) survive
            # verbatim.
            spec[key] = project_allowed(meta[key], ALLOW_THRESHOLD_KEYS)
        else:
            spec[key] = meta[key]

    if (
        str(meta.get("level", "")).lower() == "l3"
        and meta.get("quality_mode") == "task_accuracy"
    ):
        thresholds = dict(spec.get("thresholds") or {})
        thresholds.setdefault("relative_metric_error", DEFAULT_RELATIVE_METRIC_ERROR)
        spec["thresholds"] = thresholds

    return spec


# ===========================================================================
# INPUT INTERFACE (names + types only) — the `io.run_input_keys` block
# ===========================================================================
# spec.json publishes the operation MATH (via card.md) and the SHAPES (via parameters), but on its
# own it does not tell a solver the literal DICT KEYS that ``case_input`` carries. A GEMM card says
# ``C = A @ B`` and ``m=n=k=4096`` but nowhere the code keys are ``case_input["a"]`` /
# ``case_input["b"]`` (lowercase, vs the uppercase math). GEMM is guessable; ``attention_path``'s
# ``q/k/v``, ``transformer_block``'s ``weights`` bundle, or ``convolution``'s
# ``bn_weight``/``running_mean`` are not, so without this block a solver would have to guess them.
#
# ``derive_input_io`` publishes ONLY the input KEY NAMES + a coarse TYPE tag, as a pure static
# lookup. It deliberately does NOT derive the OUTPUT shape, which would require actually running
# ``torch_ref`` (for L3, loading a real checkpoint and making an ``--all`` handoff very slow).
# NO shapes, NO output contract, NO torch, NO ``build_input``, NO model load: those stay the
# card's job. The key sets are declared statically in the operator registry
# (``kacobench.operators``).
#
# TYPE TAGS (coarse by design — this is names+types, not shapes/dtypes):
#   tensor          a torch.Tensor
#   tensor_or_none  an optional torch.Tensor fixed by the checkpoint/processor contract
#   int/float/str/bool   a python scalar
#   dict            a nested config/kwargs dict (L3 ``model_config`` / ``gen_kwargs``)
#   module          a live ``nn.Module`` (the L3 reference forward handed to init/forward)
#   dtype           a ``torch.dtype`` tag (L3 ``_dtype``)

# Emitted when a runner has no map entry (a brand-new case before its key set is added). Fail-SAFE:
# a missing entry never breaks a handoff — it just points the solver at the card.
_IO_FALLBACK_NOTE = "see card.md ## Operation for the input contract"


def derive_input_io(meta: dict) -> dict[str, Any]:
    """Derive the public INPUT interface (key names + coarse type tags) for a case's meta.

    Returns ``{"run_input_keys": {name: type_tag, ...}}`` — the literal dict keys that the case's
    ``case_input`` carries, so a solver knows what to name its variables (``case_input["a"]`` not a
    guessed ``case_input["A"]``). Pure static lookup on the (public) ``runner`` + ``operation``
    discriminator: NO torch, NO ``build_input``, NO model load. Fail-SAFE — an unknown runner
    returns an empty map plus a ``note`` pointing at the card, so a brand-new case never breaks a
    handoff (the drift test flags the missing entry).

    Args:
        meta: the parsed private meta.json dict (only ``runner`` and, for conv, ``parameters.
            operation`` are read — both already public / allow-listed).

    Returns:
        ``{"run_input_keys": {...}}``, or ``{"run_input_keys": {}, "note": ...}`` if the runner is
        unknown.
    """
    if not isinstance(meta, dict):
        return {"run_input_keys": {}, "note": _IO_FALLBACK_NOTE}

    if meta.get("artifact_kind") == "kaco_l1_case":
        from kacobench.evaluation.l1.public import public_input_keys

        return public_input_keys(meta)

    # Single source of truth: the operator registry's declaration layer resolves the input keys
    # per runner (handling convolution's operation-dependence internally). None => unknown runner
    # (fail-safe: point at the card; the drift test flags the missing registry entry).
    from kacobench.operators import input_keys_for

    keys = input_keys_for(meta)
    if keys is None:
        return {"run_input_keys": {}, "note": _IO_FALLBACK_NOTE}
    return {"run_input_keys": keys}
