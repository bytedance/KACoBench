#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Build the solver-facing card while keeping private case construction behind the handoff boundary.

Materialized L1/L2 cards are rendered from an explicit public contract plus descriptors of the
materialized proxy input. They state operation semantics, the exact ``case_input`` ABI, output,
lifecycle, baseline, and scoring, but do not copy numerical distributions, profiles, generator
details, provenance, or the concrete realization into prose. L3 cards retain their existing prose,
plus the public task-quality rule and, where applicable, the split-phase output contract.

The L3 quality-gate threshold is public (``relative_metric_error <= 0.01`` is stated in every
solver-facing card and ``spec.json``); only measured baselines are secret.
:func:`card_secrets_present` is the fail-closed guard the handoff runs on every projected card.

Pure stdlib, no torch, no side effects on import. Never mutates its input.
"""

from __future__ import annotations

from typing import Any

from kacobench.caseio import DEFAULT_RELATIVE_METRIC_ERROR
from kacobench.case_spec import activation_keys
from scripts.workspace.handoff_projection import project_l12_parameters
from kacobench.operators import REGISTRY as _OP_REGISTRY


def _ensure_l3_quality_section(card_text: str, meta: dict[str, Any] | None) -> str:
    """Publish the benchmark-wide L3 task-quality rule in every solver card."""

    if not isinstance(card_text, str):
        return card_text
    if not isinstance(meta, dict):
        return card_text
    if str(meta.get("level", "")).lower() != "l3":
        return card_text
    if meta.get("quality_mode") != "task_accuracy":
        return card_text
    if "relative_metric_error" in card_text:
        return card_text
    threshold = float(
        (meta.get("thresholds") or {}).get(
            "relative_metric_error", DEFAULT_RELATIVE_METRIC_ERROR
        )
    )
    from kacobench.evaluation.scoring import metric_higher_is_better

    if metric_higher_is_better(meta):
        better, degradation = "higher", "baseline_metric - candidate_metric"
    else:
        better, degradation = "lower", "candidate_metric - baseline_metric"
    return (
        card_text.rstrip()
        + f"""

## Quality and scoring

Exact numerical agreement with the reference outputs is not required. Quality is evaluated using
the downstream-task metric described above, for which {better} is better. Let `baseline_metric`
and `candidate_metric` be the reference and candidate metrics on the same evaluation panel. Only a
worse candidate metric counts as error:

    relative_metric_error =
        max(0, {degradation}) / abs(baseline_metric)

The quality gate is:

    relative_metric_error <= {threshold:g}

The candidate metric may therefore be at most {threshold:.0%} worse than the reference metric;
a better metric is never penalized. If the reference metric is zero, the candidate must not be worse.
Passing this gate does not require reproducing reference tensors exactly.
Only the case's declared `solution.forward(...)` phase is timed. When quality passes, the speed score is:

    baseline_latency_ms / candidate_latency_ms
"""
    )


def _dtype_label(raw: str) -> str:
    return {
        "bfloat16": "BF16",
        "float16": "FP16",
        "float32": "FP32",
        "float64": "FP64",
        "int64": "int64",
        "int32": "int32",
        "bool": "bool",
    }.get(raw, raw)


def _shape_text(shape: list[Any] | tuple[Any, ...]) -> str:
    if len(shape) == 1:
        return f"({shape[0]},)"
    return "(" + ", ".join(str(x) for x in shape) + ")"


def _format_interface_entry(
    name: str, desc: dict[str, Any], *, indent: str = ""
) -> list[str]:
    kind = str(desc.get("kind", "value"))
    if kind == "tensor":
        shape = _shape_text(desc.get("shape") or [])
        dtype = _dtype_label(str(desc.get("dtype", "tensor")))
        stride = desc.get("stride")
        layout = f", stride `{tuple(stride)}`" if isinstance(stride, list) else ""
        return [
            f'{indent}- `case_input["{name}"]`: {dtype} tensor, shape `{shape}`{layout}.'
        ]
    if kind in {"bundle", "dict"}:
        label = desc.get("type") or kind
        lines = [f'{indent}- `case_input["{name}"]`: `{label}` with fields:']
        for field, child in (desc.get("fields") or {}).items():
            child_lines = _format_interface_entry(
                str(field), child, indent=indent + "  "
            )
            lines.extend(
                line.replace('`case_input["', "`").replace('"]`:', "`:", 1)
                for line in child_lines
            )
        return lines
    if kind in {"list", "tuple"}:
        return [f'{indent}- `case_input["{name}"]`: {kind}.']
    return [f'{indent}- `case_input["{name}"]`: {kind}.']


def _descriptor_shape(interface: dict[str, Any], key: str) -> tuple[Any, ...] | None:
    desc = interface.get(key) or {}
    shape = desc.get("shape")
    return tuple(shape) if isinstance(shape, list) else None


def _output_contract(meta: dict[str, Any], interface: dict[str, Any]) -> str:
    runner = str(meta.get("runner", ""))
    output_like = {
        "grouped_query_decode_reference": "q",
        "cross_attention_decoder_block_delta_reference": "decoder_x",
        "moe_path_reference": "x",
        "shared_expert_moe_path_reference": "x",
    }.get(runner)
    if output_like:
        shape = _descriptor_shape(interface, output_like)
        if shape:
            return f"Return a tensor with shape `{_shape_text(shape)}` on the input device."
    if runner == "attention_kv_reference":
        q = _descriptor_shape(interface, "q")
        if q:
            return f"Return the attention output tensor with shape `{_shape_text(q)}` on the input device."
    return "Return the PyTorch tensor specified by the operation above on the input device."


def _l1_tensor_text(desc: dict[str, Any], *, stride: bool = True) -> str:
    text = f"{_dtype_label(str(desc.get('dtype', 'tensor')))} tensor, shape `{_shape_text(desc.get('shape') or [])}`"
    if stride and isinstance(desc.get("stride"), list):
        text += f", stride `{tuple(desc['stride'])}`"
    return text


def _l1_scalar_text(kind: str) -> str:
    return "`None`" if kind == "none" else kind


def _format_l1_entry(
    label: str, desc: dict[str, Any], *, indent: str = "", stride: bool = True
) -> list[str]:
    """Render one formal-L1 value descriptor, including nested list/dict structure."""

    kind = str(desc.get("kind", "value"))
    if kind == "tensor":
        return [f"{indent}- {label}: {_l1_tensor_text(desc, stride=stride)}."]
    if kind in {"bundle", "dict"}:
        lines = [f"{indent}- {label}: `{desc.get('type') or kind}` with fields:"]
        for field, child in (desc.get("fields") or {}).items():
            lines.extend(
                _format_l1_entry(
                    f"`{field}`", child, indent=indent + "  ", stride=stride
                )
            )
        return lines
    if kind in {"list", "tuple"}:
        items = list(desc.get("items") or [])
        if not items:
            return [f"{indent}- {label}: empty {kind}."]
        if all(item == items[0] for item in items):
            item = items[0]
            item_kind = str(item.get("kind", "value"))
            head = f"{indent}- {label}: {kind} of {len(items)} items; each item is"
            if item_kind == "tensor":
                return [f"{head} a {_l1_tensor_text(item, stride=stride)}."]
            if item_kind in {"bundle", "dict"}:
                lines = [f"{head} a `{item.get('type') or item_kind}` with fields:"]
                for field, child in (item.get("fields") or {}).items():
                    lines.extend(
                        _format_l1_entry(
                            f"`{field}`", child, indent=indent + "  ", stride=stride
                        )
                    )
                return lines
            if item_kind not in {"list", "tuple"}:
                return [f"{head} {_l1_scalar_text(item_kind)}."]
        lines = [f"{indent}- {label}: {kind} of {len(items)} items:"]
        lines.extend(_format_l1_items(items, indent=indent + "  ", stride=stride))
        return lines
    return [f"{indent}- {label}: {_l1_scalar_text(kind)}."]


def _format_l1_items(
    items: list[dict[str, Any]], *, indent: str, stride: bool
) -> list[str]:
    """Render list/tuple items by index, merging consecutive identical descriptors."""

    lines: list[str] = []
    start = 0
    while start < len(items):
        end = start
        while end + 1 < len(items) and items[end + 1] == items[start]:
            end += 1
        label = f"`[{start}]`" if start == end else f"`[{start}]`..`[{end}]`"
        lines.extend(
            _format_l1_entry(label, items[start], indent=indent, stride=stride)
        )
        start = end + 1
    return lines


_L1_DTYPE_NOTE = (
    "Each tensor may be FP16, BF16, FP32 or FP64; quality is measured by relative L2 over "
    "all returned tensors."
)


def _l1_output_item(label: str, desc: dict[str, Any]) -> list[str]:
    if desc.get("kind") == "tensor":
        return [
            f"- {label}: tensor, shape `{_shape_text(desc.get('shape') or [])}` "
            f"(reference: {_dtype_label(str(desc.get('dtype')))})."
        ]
    return _format_l1_entry(label, desc, stride=False)


def _l1_output_lines(output: dict[str, Any] | None) -> list[str]:
    """State the required output structure and shapes; dtypes are informational.

    Grading requires the reference structure and shapes, accepts FP16/BF16/FP32/FP64 leaves
    (``candidate_ipc.validate_output_tree_descriptor``), and measures relative L2 in float64
    (``l1_reference.check_accuracy_contract``).
    """

    if not isinstance(output, dict):
        return [
            "Return the output specified by the operation above on the input device."
        ]
    kind = str(output.get("kind", "value"))
    if kind == "tensor":
        return [
            f"Return a tensor with shape `{_shape_text(output.get('shape') or [])}` on the "
            "input device (FP16, BF16, FP32 or FP64 is accepted; the reference returns "
            f"{_dtype_label(str(output.get('dtype')))})."
        ]
    if kind in {"bundle", "dict"}:
        fields = output.get("fields") or {}
        lines = ["Return a `dict` with these fields, on the input device:", ""]
        for field, child in fields.items():
            lines.extend(_l1_output_item(f"`{field}`", child))
        lines += ["", _L1_DTYPE_NOTE]
        if set(fields) == {"output", "new_state"}:
            lines.append(
                "Grading also runs two continuation steps that pass the returned "
                "`new_state` back as `incoming_state` together with new operands."
            )
        return lines
    if kind in {"list", "tuple"}:
        items = list(output.get("items") or [])
        lines = [f"Return a {kind} of {len(items)} tensors, on the input device:", ""]
        start = 0
        while start < len(items):
            end = start
            while end + 1 < len(items) and items[end + 1] == items[start]:
                end += 1
            label = f"`[{start}]`" if start == end else f"`[{start}]`..`[{end}]`"
            lines.extend(_l1_output_item(label, items[start]))
            start = end + 1
        lines += ["", _L1_DTYPE_NOTE]
        return lines
    return ["Return the output specified by the operation above on the input device."]


def _l1_reference_notes(
    logical: str,
    build_interface: dict[str, Any] | None,
    interface: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Symbol bindings and semantics taken from ``l1.public.public_reference``."""

    build = build_interface or {}
    fixed = 'case_context["case_input"]'
    if logical == "dense_gemm":
        return ['- `A`: `case_input["a"]`', f'- `B`: `{fixed}["b"]`'], []
    if logical == "grouped_gemm":
        return (
            [
                '- `A_e`: `case_input["experts"][e]["a"]`',
                f'- `B_e`: `{fixed}["experts"][e]["b"]`',
            ],
            [
                "The output tuple has one entry `C_e` per item of `experts`, in "
                "`experts` list order."
            ],
        )
    if logical in {"regular_convolution", "depthwise_convolution"}:
        symbols = [f'- `W`: `{fixed}["weight"]`', '- `X`: `case_input["x"]`']
        weight_shape = (build.get("weight") or {}).get("shape")
        rank = len(weight_shape) - 2 if isinstance(weight_shape, list) else None
        notes: list[str] = []
        if logical == "regular_convolution" and rank in {1, 2}:
            notes.append(
                f"The reference evaluates `torch.nn.functional.conv{rank}d(x, weight, bias, "
                'stride=conv_spec["stride"], padding=conv_spec["padding"], '
                'dilation=conv_spec["dilation"], groups=1)`; `Xpad` is `X` zero-padded by '
                '`conv_spec["padding"]`.'
            )
        elif logical == "depthwise_convolution" and rank == 1:
            notes.append(
                "The reference evaluates `torch.nn.functional.conv1d(torch.nn.functional.pad("
                'x, (conv_spec["left_pad"], conv_spec["right_pad"])), weight, bias, stride=1, '
                'padding=0, dilation=1, groups=conv_spec["groups"])`; `Xpad` is `X` '
                'zero-padded by `conv_spec["left_pad"]` on the left and '
                '`conv_spec["right_pad"]` on the right.'
            )
        elif logical == "depthwise_convolution" and rank == 2:
            notes.append(
                "The reference evaluates `torch.nn.functional.conv2d(x, weight, bias, "
                'stride=(1, 1), padding=tuple(conv_spec["padding"]), dilation=(1, 1), '
                'groups=conv_spec["groups"])`; `Xpad` is `X` zero-padded by '
                '`conv_spec["padding"]`.'
            )
        bias_kind = (build.get("bias") or {}).get("kind")
        if bias_kind == "tensor":
            notes.append(
                f'The reference adds `{fixed}["bias"][co]` to every output position of '
                "output channel `co`; the formula above omits this bias term."
            )
        elif bias_kind == "none":
            notes.append(
                f'`{fixed}["bias"]` is `None` for this case, so the reference adds no bias.'
            )
        return symbols, notes
    if logical == "indexed_dot_product":
        return (
            ['- `Q`: `case_input["q"]`', '- `K`: `case_input["k"]`'],
            [
                "For block `b`, with `query_start`, `query_size`, `key_start`, `key_size` "
                'taken from `case_input["blocks"][b]`, the reference computes '
                "`torch.bmm(q[:, query_start:query_start + query_size, :], "
                "k[:, key_start:key_start + key_size, :].transpose(1, 2))` (batched over "
                "heads). The output tuple has one entry per block, in `blocks` order."
            ],
        )
    if logical == "indexed_sum":
        if "destination_offsets" in interface:
            return [], [
                "Destination `d` aggregates the sources "
                "`source_indices[destination_offsets[d]:destination_offsets[d+1]]` with the "
                "weights `weights[:, destination_offsets[d]:destination_offsets[d+1]]`, per "
                "head: `out[h, d, :] = sum_j weights[h, j] * values[h, source_indices[j], :]` "
                "for `j` in `destination_offsets[d]:destination_offsets[d+1]`. The output has "
                "`len(destination_offsets) - 1` destinations. All names refer to "
                "`case_input` fields."
            ]
        return [], [
            "The reference computes `out = (weights.unsqueeze(-1) * values).sum(dim=1)`, "
            "i.e. `out[t, :] = sum_s weights[t, s] * values[t, s, :]` over the source axis "
            '`s`. `case_input["expert_ids"]` is supplied but not read by the reference sum.'
        ]
    return [], []


def _l1_operation_lines(
    meta: dict[str, Any],
    build_interface: dict[str, Any] | None = None,
    interface: dict[str, Any] | None = None,
) -> list[str]:
    """Public formal-L1 operation text, symbol bindings, and head sharing.

    Operation, boundary, batched-GEMM roles, recurrence symbols, and head sharing are verbatim
    from meta; the remaining bindings follow ``l1.public.public_reference``.
    """

    lines = ["", "## Operation", ""]
    operation = meta.get("public_operation")
    if isinstance(operation, str) and operation:
        lines.append(f"`{operation}`")
    boundary = meta.get("tensor_boundary")
    if isinstance(boundary, str) and boundary:
        lines += ["", f"Boundary: {boundary}"]

    contract = meta.get("numerical_and_structural_contract") or {}
    contract_input = contract.get("input") or {}
    contract_case = contract.get("case") or {}
    bindings: list[str] = []
    logical = str(meta.get("problem_id", ""))
    if logical == "batched_gemm":
        # operand_left/operand_right.role name the public-operation symbols for the
        # runtime `left` / compact physical-right operands.
        for operand, key in (
            ("operand_left", "left"),
            ("operand_right", "right_physical"),
        ):
            role = (contract_input.get(operand) or {}).get("role")
            if isinstance(role, str) and role:
                bindings.append(f'- `{role}`: `case_input["{key}"]`')
    elif logical in {
        "elementwise_vector_state_recurrence",
        "direct_matrix_state_recurrence",
        "corrective_matrix_state_recurrence",
    }:
        fixed = set(
            ((meta.get("operand_visibility") or {}).get("fixed_build_time")) or []
        )
        for key, operand in (contract_case.get("operands") or {}).items():
            if not isinstance(operand, dict) or not operand.get("symbol"):
                continue
            where = (
                f'`case_context["case_input"]["{key}"]`'
                if key in fixed
                else f'`case_input["operands"]["{key}"]`'
            )
            line = f"- `{operand['symbol']}`: {where}"
            if operand.get("shape"):
                line += f", axes `{operand['shape']}`"
            if operand.get("role"):
                line += f" ({operand['role']})"
            bindings.append(line)
    symbols, notes = _l1_reference_notes(logical, build_interface, interface or {})
    bindings += symbols
    if bindings:
        lines += ["", "Symbols:", ""] + bindings
    for note in notes:
        lines += ["", note]

    sharing = contract_case.get("head_sharing_contract") or {}
    mapping = sharing.get("mapping")
    if isinstance(mapping, str) and mapping:
        lines += ["", f"Head sharing: `{mapping}`."]
        note = sharing.get("note")
        if isinstance(note, str) and note:
            lines.append(note)
    return lines


def _is_formal_l1(meta: dict[str, Any]) -> bool:
    return (
        meta.get("artifact_kind") == "kaco_l1_case"
        and str(meta.get("level", "")).lower() == "l1"
    )


def _project_formal_l1_card(
    meta: dict[str, Any],
    interface: dict[str, Any],
    build_interface: dict[str, Any] | None,
    output_interface: dict[str, Any] | None,
) -> str:
    lines = [
        f"# {meta.get('problem_id', 'problem')} / {meta.get('case_id', 'case')}",
        "",
        f"**Level** {str(meta.get('level', '')).upper()} · **Family** {meta.get('family', '')}",
        "",
        "## Task",
        "",
        "Implement the operation below and return the required output.",
    ]
    lines += _l1_operation_lines(meta, build_interface, interface)
    lines += ["", "## Input and output interface", ""]
    if build_interface is not None:
        if build_interface:
            lines += [
                '`__init__(case_context)` receives these fixed fields in `case_context["case_input"]`:',
                "",
            ]
            for key, desc in build_interface.items():
                lines.extend(
                    _format_l1_entry(f'`case_context["case_input"]["{key}"]`', desc)
                )
            lines.append("")
        else:
            lines += [
                '`__init__(case_context)` receives an empty `case_context["case_input"]`; '
                "there are no fixed fields.",
                "",
            ]
    lines += ["`forward(case_input)` receives:", ""]
    for key, desc in interface.items():
        lines.extend(_format_l1_entry(f'`case_input["{key}"]`', desc))
    lines += [""] + _l1_output_lines(output_interface) + [""]
    if build_interface:
        lines.append(
            'The fixed fields in `case_context["case_input"]` keep stable storage across '
            "construction and later calls; `__init__()` may preprocess them. The "
            "`forward(case_input)` fields are supplied on each call."
        )
    elif build_interface is not None:
        lines.append("All operands are supplied to `forward(case_input)` on each call.")
    lines += [
        "",
        "The self-check workspace contains one fixed proxy realization. Official evaluation "
        "refreshes inputs according to the lifecycle above.",
    ]
    params = project_l12_parameters(meta)
    if params:
        lines += ["", "## Public parameters", ""]
        lines.extend(f"- `{key} = {value!r}`" for key, value in params.items())
    lines += [
        "",
        "## Reference baseline",
        "",
        "The reference directly evaluates the operation above using the supplied inputs.",
        "",
        "## Timing and scoring",
        "",
        "Only `solution.forward(case_input)` is timed. Input construction, output validation, "
        "and evaluator-side metric computation are outside the candidate timing region.",
        "",
        "Quality uses only `relative_l2`. The candidate must be no worse than the frozen "
        "INT8 baseline evaluated on the same input; the public self-check value is stated "
        "below and official grading recomputes it on private inputs.",
        "",
        "",
        "The score is:",
        "",
        "    baseline_latency_ms / candidate_latency_ms",
        "",
    ]
    return "\n".join(lines)


def _project_l12_card(meta: dict[str, Any], interface: dict[str, Any]) -> str:
    runner = str(meta.get("runner", ""))
    spec = _OP_REGISTRY.get(runner)
    operation = meta.get("operation") or (meta.get("parameters") or {}).get("operation")
    body = spec.handoff_body_for(operation).strip() if spec is not None else ""
    params = project_l12_parameters(meta)
    dynamic = activation_keys(meta)
    keys = list(interface)

    lines = [
        f"# {meta.get('problem_id', 'problem')} / {meta.get('case_id', 'case')}",
        "",
        f"**Level** {str(meta.get('level', '')).upper()} · **Family** {meta.get('family', '')}",
        "",
        "## Task",
        "",
        "Implement the operation below and return the required output.",
    ]
    if body:
        lines += ["", "## Operation", "", body]
    lines += [
        "",
        "## Input and output interface",
        "",
        "`forward(case_input)` receives:",
        "",
    ]
    for key in keys:
        lines.extend(_format_interface_entry(key, interface[key]))
    lines += ["", _output_contract(meta, interface), ""]

    lines += [
        "The evaluator reuses inputs for correctness checks, so modifying their contents may lead to incorrect verdicts.",
        "",
    ]

    changing = (
        list(keys) if dynamic is None else [key for key in dynamic if key in interface]
    )
    fixed = [key for key in keys if key not in changing]
    if changing:
        lines += [
            "Runtime fields: "
            + ", ".join(f"`{key}`" for key in changing)
            + ". Official timing calls `forward` repeatedly on the same input object with "
            "unchanged contents. Every call must compute the output from these fields; "
            "returning a result cached from an earlier call (for example keyed on tensor "
            "identity or data pointers) is not a valid solution and is rejected by review."
        ]
    if fixed:
        lines += [
            "The remaining fields form the fixed operator/format state and retain stable "
            "storage across construction and subsequent calls; `__init__()` may preprocess them."
        ]
    lines += [
        "",
        "The self-check workspace contains one fixed proxy realization. Official evaluation "
        "uses the case's private captured inputs with the same lifecycle.",
    ]

    if params:
        lines += ["", "## Public parameters", ""]
        lines.extend(f"- `{key} = {value!r}`" for key, value in params.items())

    lines += [
        "",
        "## Reference baseline",
        "",
        "The reference directly evaluates the operation above using the supplied inputs.",
    ]
    lines += [
        "",
        "## Timing and scoring",
        "",
        "Only `solution.forward(case_input)` is timed. Input construction, output validation, "
        "and evaluator-side metric computation are outside the candidate timing region.",
        "",
        "Quality uses only `relative_l2`. Exact numerical agreement is not required; "
        "the candidate must satisfy the effective INT8-derived limit stated below.",
        "",
    ]
    lines += [
        "",
        "The score is:",
        "",
        "    baseline_latency_ms / candidate_latency_ms",
        "",
    ]
    return "\n".join(lines)


_TRANSFORMER_PHASE_HEADING = "## Split-phase output contract"


def _ensure_transformer_phase_contract(
    card_text: str, meta: dict[str, Any] | None
) -> str:
    """Publish the single forward() ABI shared by phase timing and hybrid quality."""
    params = meta.get("parameters") if isinstance(meta, dict) else None
    if (
        not isinstance(card_text, str)
        or not isinstance(params, dict)
        or params.get("phase_protocol") != "transformer_prefill_decode_v1"
        or str(params.get("phase")) not in {"prefill", "decode"}
        or _TRANSFORMER_PHASE_HEADING in card_text
    ):
        return card_text
    return card_text.rstrip() + (
        "\n\n## Split-phase output contract\n\n"
        "For every call in this leaf, `solution.forward(case_input)` must return an HF-style "
        "model output, or a dict, containing finite `logits` and the updated "
        "`past_key_values`. The same return contract is used by self-check, timing, and "
        "official quality evaluation; there is no separate quality-only mode. Timing measures "
        "only `solution.forward` and extracts its logits after the timed call.\n"
    )


def project_card(
    card_text: str,
    *,
    meta: dict[str, Any] | None = None,
    interface: dict[str, Any] | None = None,
    build_interface: dict[str, Any] | None = None,
    output_interface: dict[str, Any] | None = None,
) -> str:
    """Return the solver-facing card: rendered for L1/L2, L3 prose plus the public quality rule."""
    if isinstance(meta, dict) and str(meta.get("level", "")).lower() in {"l1", "l2"}:
        if isinstance(interface, dict):
            if _is_formal_l1(meta):
                return _project_formal_l1_card(
                    meta, interface, build_interface, output_interface
                )
            return _project_l12_card(meta, interface)
        # Direct callers that project without a built interface retain their source contract. The
        # real handoff path always supplies a descriptor for every materialized L1/L2 proxy.
        if isinstance(card_text, str):
            return card_text

    return _ensure_transformer_phase_contract(
        _ensure_l3_quality_section(card_text, meta), meta
    )


def card_secrets_present(card_text: str, meta: dict) -> list[str]:
    """FAIL-CLOSED verifier: list concrete secrets from ``meta`` that STILL appear in ``card_text``.

    Intended use: ``assert card_secrets_present(project_card(card), meta) == []`` in a build step so
    the distribution fails CLOSED if any measured answer appears in a solver-facing card.

    Under the open-threshold policy the gate VALUE
    (``meta["thresholds"]["relative_metric_error"]``) is PUBLIC and is NOT flagged. The verifier
    flags only the answer-side material:
      * ``meta.get("_threshold_status")`` verbatim, if present;
      * generic measured-answer signatures still present anywhere in the card (case-insensitive):
        ``scored 0.``, ``held-out 0.``, ``int8 lossless``, ``naive int4``, ``RTN delta``,
        ``measured_2026``, ``_threshold_status``.

    Returns ``[]`` when clean.
    """
    findings: list[str] = []
    if not isinstance(card_text, str):
        return ["card_text is not a string"]
    low = card_text.lower()

    meta = meta if isinstance(meta, dict) else {}

    # The committed threshold value is PUBLIC (open-threshold policy) and intentionally NOT flagged.

    # 1. The _threshold_status provenance stamp, verbatim.
    status = meta.get("_threshold_status")
    if isinstance(status, str) and status and status.lower() in low:
        findings.append(f"_threshold_status present: {status}")

    # 2. Generic measured-answer signatures (the explicit minimum set from the contract).
    generic = (
        "scored 0.",
        "held-out 0.",
        "int8 lossless",
        "naive int4",
        "rtn delta",
        "measured_2026",
        "_threshold_status",
    )
    for sig in generic:
        if sig in low:
            findings.append(f"signature present: {sig}")

    return findings
