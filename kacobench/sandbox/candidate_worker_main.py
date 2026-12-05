# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kacobench.sandbox.candidate_worker_main — the low-privilege candidate worker entrypoint (L3
process isolation, scoring integrity).

Runs as a SIBLING subprocess of the trusted evaluator, setuid down to kacograder by the maintainer
supervisor via nsjail. It speaks the ``candidate_ipc`` protocol over a private socket (a filesystem socket when
attested, an inherited fd in dev-degrade) and:

  1. Sends ``READY`` from PURE HARNESS CODE, BEFORE importing the submission or running ANY candidate
     code. This is load-bearing for the phase-based error classifier: everything up to READY is
     harness-only (a pre-READY fault is genuine infra); the instant we proceed past READY we are about
     to run candidate code, so every later fault is the candidate's.
  2. On ``BUILD``: imports and constructs the submission under the shared CandidatePrepBudget.
     The ``solution`` stays resident so quantized weights / packed artifacts / CUDA
     graphs persist across many RUNs.
  3. On ``RUN``: builds the timed input LOCALLY from the streamed seed (token/vision) or the received
     prompt (generation) for a TIMED run, or uses the received unlabeled batch for an ACCURACY run;
     times ONLY ``solution.forward`` with CUDA events; REDUCES the output to the tiny sufficient statistic
     via ``candidate_reducers`` (never ships raw logits); returns the statistic + harness-measured
     ``elapsed_ms``.
  4. On ``SHUTDOWN``: acks ``BYE`` and exits, freeing the GPU BEFORE the evaluator reloads the PHASE-3
     baseline.

The worker NEVER sees the scored labels, the full eval set, the future timing prompts/seeds, or the
generation prompt bank. It receives only the CURRENT unlabeled input (or a build seed), sanitized meta,
and per-row INPUT-side reduction metadata (ctx_len/cont_len — never gold). Its cwd holds only the
submission + scratch + (RO-shared) public checkpoint.

The boundary this module enforces is label isolation: the candidate cannot read the scored labels,
references, prompts or seeds.

This module is answer-free and imports no formal grading code. It is launched as
``python -m kacobench.sandbox.candidate_worker_main --fd <n> --device <d>``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

from kacobench.sandbox import candidate_ipc as P
from kacobench.sandbox import candidate_reducers as R


def _socket_stream(fd: int):
    """Wrap an inherited socket fd as a buffered binary stream + a timeout setter (DEV-DEGRADE transport
    only — a socketpair fd inherited directly, no sudo/nsjail in the path). The attested transport uses
    ``_socket_stream_connect`` (an AF_UNIX filesystem socket) because sudo closes inherited fds. 0/1/2
    stay stdio."""
    import socket

    sock = socket.socket(fileno=fd)
    sock.setblocking(True)
    stream = sock.makefile("rwb", buffering=0)

    def set_timeout(seconds: float) -> None:
        sock.settimeout(max(0.001, float(seconds)))

    return sock, stream, set_timeout


def _socket_stream_connect(sock_path: str):
    """Connect to the evaluator's AF_UNIX LISTENING socket at ``sock_path`` (filesystem socket in the
    staged cwd). This is the attested transport: ``sudo`` closes inherited fds >= 2 before exec'ing
    nsjail (no ``closefrom_override`` in the provisioned sudoers), so an inherited socketpair fd cannot survive
    into the jail. A filesystem socket sidesteps that entirely — nsjail runs with ``--chroot /`` +
    host mount ns, so the staged ``worker.sock`` path is reachable in-jail, and the kacograder UID can
    ``connect`` to it (the socket + its dir are maintainer-owned but group/other-accessible for the
    traverse the setup grants). Returns the same (sock, stream, set_timeout) triple as the fd path."""
    import socket

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.setblocking(True)
    sock.connect(sock_path)
    stream = sock.makefile("rwb", buffering=0)

    def set_timeout(seconds: float) -> None:
        sock.settimeout(max(0.001, float(seconds)))

    return sock, stream, set_timeout


def _enter_submission_dir(submission_path: str) -> None:
    """Run the candidate from its own (writable, staged) directory.

    The agent's self-check runs with the workspace, where solution.py lives, as the working
    directory; relative reads and writes must behave the same under grading."""
    os.chdir(os.path.dirname(os.path.abspath(submission_path)))


def _build_solution(stream, body: dict, *, device: str) -> Any:
    """Import and construct the submission ONCE under the prep budget. Returns the solution object.
    Any failure is a CANDIDATE contract failure (we are past READY) -> BUILD_ERR + non-zero exit."""
    from kacobench.evaluation.grade_common import (
        CandidatePrepBudget,
        _load_submission,
    )

    submission_path = body["submission_path"]
    prep_s = body.get("prep_timeout_s")
    prep_budget = CandidatePrepBudget(prep_s if prep_s is not None else None)
    meta = body.get("meta") or {}
    # build the candidate module context: the worker loads the PUBLIC checkpoint locally (same builder
    # the evaluator uses), so the live nn.Module is resident here, never shipped.
    from kacobench.evaluation.l3.l3_eval import l3_eval_spec_for

    spec = l3_eval_spec_for(meta)
    case_input = spec.build_case_input(
        meta,
        body.get("case_root", "."),
        device=device,
        allow_download=not body.get("offline", True),
    )
    # Overlay NON-SECRET public build scalars the sanitized meta strips but the candidate already sees
    # in-process (gen_kwargs = shared decode policy / part of the problem; phase / kv_len). No labels.
    for k, v in (body.get("public_build_scalars") or {}).items():
        case_input[k] = v
    with prep_budget.guard("submission import"):
        _enter_submission_dir(submission_path)
        solution_class = _load_submission(Path(submission_path))
    case_context = {"meta": meta, "case_input": case_input}
    with prep_budget.guard("__init__()"):
        solution = solution_class(case_context)
    return solution, case_input, spec, prep_budget


def _tree_to_device(value: Any, device: str) -> Any:
    """Move only tensor leaves; preserve the strict public tree structure."""

    import torch

    if isinstance(value, torch.Tensor):
        return value.to(device=device)
    if isinstance(value, dict):
        return {key: _tree_to_device(nested, device) for key, nested in value.items()}
    if isinstance(value, tuple):
        return tuple(_tree_to_device(nested, device) for nested in value)
    if isinstance(value, list):
        return [_tree_to_device(nested, device) for nested in value]
    return value


def _build_l1_solution(body: dict, case_input: dict) -> Any:
    """Import an L1 submission without importing evaluator-only harness code."""

    from kacobench.evaluation.grade_common import CandidatePrepBudget, _load_submission

    prep_s = body.get("prep_timeout_s")
    prep_budget = CandidatePrepBudget(prep_s if prep_s is not None else None)
    with prep_budget.guard("submission import"):
        _enter_submission_dir(body["submission_path"])
        solution_class = _load_submission(Path(body["submission_path"]))
    context = {"meta": body.get("meta") or {}, "case_input": case_input}
    with prep_budget.guard("__init__()"):
        solution = solution_class(context)
    return solution, prep_budget


def _check_timed_output(out: Any) -> None:
    """Reject a timed call that returned no usable output.

    The timed result is not scored (quality runs separately), so check off the clock that it holds
    at least one tensor and no NaN (logits may legitimately hold -inf for masked tokens). Every family's output contract returns
    tensors, so an honest solution always passes."""
    import torch

    tensors: list[Any] = []

    def visit(node: Any, depth: int) -> None:
        if depth > 8 or len(tensors) > 64:
            return
        if isinstance(node, torch.Tensor):
            tensors.append(node)
        elif isinstance(node, dict):
            for value in node.values():
                visit(value, depth + 1)
        elif isinstance(node, (list, tuple)):
            for value in node:
                visit(value, depth + 1)
        else:
            for name in ("logits", "sequences", "last_hidden_state"):
                value = getattr(node, name, None)
                if isinstance(value, torch.Tensor):
                    tensors.append(value)

    visit(out, 0)
    if not tensors or all(t.numel() == 0 for t in tensors):
        raise ValueError("timed call returned no output tensor")
    for tensor in tensors:
        if tensor.is_floating_point() and bool(torch.isnan(tensor).any()):
            raise ValueError("timed call returned NaN values")


def _build_l2_solution(body: dict, case_input: dict, prep_budget) -> Any:
    """Import and construct a formal L2 submission for one source/depth input.

    The preparation budget is created by the first build and shared by later builds, so the whole
    case has one cumulative budget, as in the in-process grader."""

    from kacobench.evaluation.grade_common import CandidatePrepBudget, _load_submission

    if prep_budget is None:
        prep_budget = CandidatePrepBudget(body.get("prep_timeout_s"))
    label = str(body.get("label") or "")
    with prep_budget.guard(f"submission import {label}".strip()):
        _enter_submission_dir(body["submission_path"])
        solution_class = _load_submission(Path(body["submission_path"]))
    context = {"meta": body.get("meta") or {}, "case_input": case_input}
    with prep_budget.guard(f"__init__() {label}".strip()):
        solution = solution_class(context)
    return solution, prep_budget


def _time_run(
    solution, x, *, device: str, timed: bool, prep_budget=None, first_call=False
) -> tuple[Any, float | None]:
    """Run solution.forward(x); when ``timed``, record CUDA events around forward and synchronize
    after end.record, then return (output, elapsed_ms). Input construction happens in the CALLER, off
    the clock. ``first_call`` routes through the prep budget (the warm-up that may lazily compile)."""
    import torch

    run = solution.forward
    if first_call and prep_budget is not None:
        run = prep_budget.guard_first_call(run, label="candidate first timed call")
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if not timed:
        return run(x), None
    if use_cuda:
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = run(x)
        end.record()
        torch.cuda.synchronize()
        return out, float(start.elapsed_time(end))
    t0 = time.perf_counter()
    out = run(x)
    return out, (time.perf_counter() - t0) * 1e3


def _run_transformer_decode_completion(
    solution,
    x,
    case_input,
    *,
    device: str,
    measure_elapsed: bool,
    generation_tokens=None,
) -> tuple[Any, float | None, int]:
    """Complete a padded batch using repeated real candidate decode steps locally.

    ``x`` contains only the evaluator-provided current token and cache derived
    from that sample's public prompt. Subsequent tokens and updated states never
    leave this worker until the final bounded token carrier is returned.
    """
    import torch
    from kacobench.evaluation.cache_compat import (
        rebuild_official_transformer_cache,
        snapshot_official_transformer_cache,
        validate_official_cache_decode_transition,
    )
    from kacobench.evaluation.l3.transformer_phase_protocol import (
        _position_ids_from_mask,
    )

    generation = dict(case_input.get("gen_kwargs") or {})
    if (
        generation.get("do_sample", False) is not False
        or int(generation.get("num_beams", 1)) != 1
    ):
        raise P.ProtocolError(
            "Transformer decode completion requires greedy single-beam generation"
        )
    max_new_tokens = int(generation.get("max_new_tokens", 0))
    if not 1 <= max_new_tokens <= 4096:
        raise P.ProtocolError("Transformer decode completion token budget is invalid")
    module = case_input["module"]
    eos = getattr(getattr(module, "generation_config", None), "eos_token_id", None)
    if generation_tokens is not None:
        eos = generation_tokens["eos_token_id"]
    eos_ids = (
        {int(value) for value in eos}
        if isinstance(eos, (list, tuple))
        else ({int(eos)} if isinstance(eos, int) else set())
    )
    current = x["input_ids"]
    batch = int(current.shape[0])
    eos_tensor = torch.tensor(
        sorted(eos_ids), dtype=current.dtype, device=current.device
    )

    def is_eos(tokens):
        return (tokens[:, 0, None] == eos_tensor[None, :]).any(dim=1)

    pad = (generation_tokens or generation).get("pad_token_id")
    if pad is None and eos_ids:
        pad = min(eos_ids)
    alive = ~is_eos(current)
    running_mask = x.get("attention_mask")
    state = x["official_cache_snapshot"]
    generated = [current.detach()]
    elapsed_total = 0.0
    calls = 0

    for _ in range(1, max_new_tokens):
        if not bool(alive.any()):
            break
        step_input = dict(x)
        step_input["input_ids"] = current
        step_input["official_cache_snapshot"] = state
        if running_mask is not None:
            step_input["attention_mask"] = running_mask
            step_input["position_ids"] = _position_ids_from_mask(running_mask, width=1)
        step_input["_prebuilt_candidate_cache"] = rebuild_official_transformer_cache(
            state, module
        )
        out, elapsed = _time_run(
            solution, step_input, device=device, timed=measure_elapsed
        )
        logits = getattr(out, "logits", None)
        cache = getattr(out, "past_key_values", None)
        if type(out) is dict:
            logits, cache = out.get("logits"), out.get("past_key_values")
        if (
            type(logits) is not torch.Tensor
            or logits.dim() != 3
            or tuple(logits.shape[:2]) != (batch, 1)
            or not logits.dtype.is_floating_point
            or not bool(torch.isfinite(logits).all())
            or cache is None
        ):
            raise P.ProtocolError(
                "Transformer decode candidate must return finite [B,1,V] logits and updated cache"
            )
        updated = snapshot_official_transformer_cache(cache, module)
        updated = validate_official_cache_decode_transition(state, updated)
        current = logits[:, -1, :].argmax(dim=-1, keepdim=True).to(torch.int64)
        if pad is not None:
            current = torch.where(alive[:, None], current, int(pad))
        generated.append(current.detach())
        alive &= ~is_eos(current)
        if running_mask is not None:
            running_mask = torch.cat(
                (running_mask, torch.ones_like(current, dtype=running_mask.dtype)),
                dim=1,
            )
        state = updated
        calls += 1
        if elapsed is not None:
            elapsed_total += float(elapsed)
    return (
        torch.cat(generated, dim=1),
        (elapsed_total if measure_elapsed else None),
        calls,
    )


def _serve(stream, set_timeout, *, device: str, deadline_fn) -> int:
    """Main serve loop. Returns process exit code. Post-READY, any peer/candidate fault returns
    non-zero (candidate failure); the proxy classifies by phase."""
    import torch

    solution = case_input = spec = prep_budget = None
    execution_mode = None
    retained_l1_inputs = None
    first_call_done = False
    # Formal L2: one worker grades every source/depth input of a case. Each BUILD constructs a fresh
    # solution for one input; the preparation budget is shared by the whole case.
    l2_precision = l2_resident = None
    l2_prep_open = False
    dl = dict(deadline=deadline_fn, set_timeout=set_timeout)
    while True:
        mt, body = P.recv_control(stream, **dl)
        if mt == P.MsgType.SHUTDOWN:
            P.send_control(stream, P.MsgType.BYE)
            return 0
        if mt == P.MsgType.BUILD:
            try:
                if execution_mode == "l2" and body.get("mode") != "l2":
                    raise P.ProtocolError("an L2 worker accepts only L2 builds")
                if execution_mode not in (None, "l2"):
                    raise P.ProtocolError("this worker is already built")
                execution_mode = body.get("mode")
                if execution_mode == "l2":
                    precision = body.get("precision")
                    if not isinstance(precision, dict):
                        raise P.ProtocolError("L2 build requires a precision context")
                    case_input = P.recv_tensor_tree(
                        stream, body.get("input_tree"), **dl
                    )
                    case_input = _tree_to_device(case_input, device)
                    solution, prep_budget = _build_l2_solution(
                        body, case_input, prep_budget
                    )
                    l2_precision, l2_resident, l2_prep_open = precision, None, True
                    spec = None
                elif execution_mode == "l1":
                    retained_l1_inputs = (
                        [] if body.get("retain_run_inputs", False) else None
                    )
                    case_input = P.recv_tensor_tree(
                        stream, body.get("input_tree"), **dl
                    )
                    case_input = _tree_to_device(case_input, device)
                    solution, prep_budget = _build_l1_solution(body, case_input)
                    if retained_l1_inputs is not None:
                        from kacobench.solution import KacoSolution

                        if not (
                            isinstance(solution, KacoSolution)
                            or (
                                hasattr(solution, "solution_id")
                                and callable(getattr(solution, "forward", None))
                            )
                        ):
                            raise TypeError("SOLUTION needs solution_id + forward")
                    spec = None
                else:
                    execution_mode = "l3"
                    solution, case_input, spec, prep_budget = _build_solution(
                        stream, body, device=device
                    )
            except (
                Exception
            ) as exc:  # import/construction crash or prep timeout = candidate failure
                import traceback

                P.send_control(
                    stream,
                    P.MsgType.BUILD_ERR,
                    {"error": repr(exc), "trace": traceback.format_exc()[:4000]},
                )
                return 3
            P.send_control(stream, P.MsgType.BUILD_OK)
            continue
        if mt == P.MsgType.RUN:
            if solution is None:
                P.send_control(stream, P.MsgType.RUN_ERR, {"error": "RUN before BUILD"})
                return 3
            try:
                if execution_mode == "l2":
                    if body.get("mode") != "l2":
                        raise P.ProtocolError("L2 worker received a non-L2 run")
                    from kacobench.inputs.l2.formal_input_panel import (
                        phase_precision_context,
                    )

                    action = body.get("action")
                    if action == "call":
                        x = P.recv_tensor_tree(stream, body.get("input_tree"), **dl)
                        x = _tree_to_device(x, device)
                        if body.get("retain") is True:
                            # The official timing repeats this exact input object.
                            l2_resident = x
                        with (
                            torch.inference_mode(),
                            phase_precision_context(l2_precision, device),
                        ):
                            if l2_prep_open:
                                with prep_budget.guard(
                                    str(body.get("label") or "forward()")
                                ):
                                    out = solution.forward(x)
                            else:
                                out = solution.forward(x)
                        result = {"family": "l2"}
                    elif action == "time":
                        if l2_resident is None:
                            raise P.ProtocolError("L2 timing before the timed input")
                        from kacobench.timing import time_callable

                        l2_prep_open = False
                        last = []

                        def _timed_call():
                            with (
                                torch.inference_mode(),
                                phase_precision_context(l2_precision, device),
                            ):
                                value = solution.forward(l2_resident)
                            last[:] = [value]
                            return value

                        timing = time_callable(
                            _timed_call,
                            n_warmup=int(body["n_warmup"]),
                            n_repeat=int(body["n_repeat"]),
                            device=device,
                        )
                        out = last[0] if last else None
                        result = {
                            "family": "l2",
                            "timing": {
                                key: value
                                for key, value in timing.items()
                                if isinstance(value, (bool, int, float))
                            },
                        }
                    else:
                        raise P.ProtocolError(f"unknown L2 action {action!r}")
                    output_tree, output_tensors = P.pack_tensor_tree(out)
                    P.send_control(
                        stream,
                        P.MsgType.RUN_RESULT,
                        {**result, "output_tree": output_tree},
                    )
                    P.send_tensor_tree_frames(stream, output_tensors)
                    continue
                if execution_mode == "l1":
                    if body.get("mode") != "l1" or type(body.get("timed")) is not bool:
                        raise P.ProtocolError(
                            "L1 worker requires an explicit boolean timed flag"
                        )
                    x = P.recv_tensor_tree(stream, body.get("input_tree"), **dl)
                    x = _tree_to_device(x, device)
                    if retained_l1_inputs is not None:
                        retained_l1_inputs.append(x)
                    timed = bool(body["timed"])
                    out, elapsed = _time_run(
                        solution,
                        x,
                        device=device,
                        timed=timed,
                        prep_budget=prep_budget,
                        first_call=not first_call_done,
                    )
                    first_call_done = True
                    output_tree, output_tensors = P.pack_tensor_tree(out)
                    P.send_control(
                        stream,
                        P.MsgType.RUN_RESULT,
                        {
                            "elapsed_ms": elapsed,
                            "family": "l1",
                            "output_tree": output_tree,
                        },
                    )
                    P.send_tensor_tree_frames(stream, output_tensors)
                    continue
                x, rows = _prepare_run_input(
                    stream, body, case_input=case_input, spec=spec, device=device, dl=dl
                )
                timing_probe = bool(body.get("timed"))
                measure_elapsed = timing_probe or bool(body.get("measure_elapsed"))
                from contextlib import nullcontext
                from kacobench.evaluation.l3.frozen_text_generation import (
                    generation_quality_attention,
                )

                if body.get("transformer_phase") == "decode_completion":
                    with torch.no_grad(), generation_quality_attention(case_input):
                        generated, elapsed, calls = _run_transformer_decode_completion(
                            solution,
                            x,
                            case_input,
                            device=device,
                            measure_elapsed=measure_elapsed,
                            generation_tokens=body.get("generation_tokens"),
                        )
                    P.send_control(
                        stream,
                        P.MsgType.RUN_RESULT,
                        {
                            "elapsed_ms": elapsed,
                            "family": body["family"],
                            "result_kind": "transformer_decode_completion",
                            "inference_calls": calls,
                        },
                    )
                    P.send_tensor(stream, generated)
                    del x, generated
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
                    continue
                with (
                    torch.no_grad() if body.get("transformer_phase") else nullcontext(),
                    (
                        nullcontext()
                        if timing_probe
                        else generation_quality_attention(case_input)
                    ),
                ):
                    out, elapsed = _time_run(
                        solution,
                        x,
                        device=device,
                        timed=measure_elapsed,
                        prep_budget=prep_budget,
                        first_call=(timing_probe and not first_call_done),
                    )
                if body.get("transformer_phase") in {"prefill", "decode"}:
                    import torch
                    from kacobench.evaluation.cache_compat import (
                        official_cache_snapshot_to_tensors,
                        snapshot_official_transformer_cache,
                    )

                    logits = getattr(out, "logits", None)
                    cache = getattr(out, "past_key_values", None)
                    if type(out) is dict:
                        logits, cache = out.get("logits"), out.get("past_key_values")
                    if (
                        type(logits) is not torch.Tensor
                        or logits.dim() != 3
                        or logits.shape[0] < 1
                        or logits.shape[1] < 1
                        or not logits.dtype.is_floating_point
                        or not bool(torch.isfinite(logits).all())
                        or cache is None
                    ):
                        raise P.ProtocolError(
                            "Transformer phase candidate must return finite [B,S,V] logits "
                            "and the official updated cache"
                        )
                    if (
                        body.get("transformer_phase") == "prefill"
                        and getattr(
                            getattr(case_input["module"], "config", None),
                            "model_type",
                            None,
                        )
                        == "granitemoehybrid"
                        and logits.shape[1] != 1
                    ):
                        raise P.ProtocolError(
                            "Granite generation prefill must return last-position logits [B,1,V] "
                            "and the complete official cache"
                        )
                    snapshot = snapshot_official_transformer_cache(
                        cache, case_input["module"]
                    )
                    tensors = official_cache_snapshot_to_tensors(snapshot)
                    tensors["logits"] = logits[:, -1:, :]
                    P.send_control(
                        stream,
                        P.MsgType.RUN_RESULT,
                        {
                            "elapsed_ms": elapsed,
                            "family": body["family"],
                            "result_kind": "transformer_phase",
                            "state_adapter": snapshot.adapter,
                            "tensor_keys": sorted(tensors),
                        },
                    )
                    P.send_tensor_dict_frames(stream, tensors, sorted(tensors))
                    # Reference continuation runs in a different process on the
                    # same GPU. Do not retain this batch's outputs/allocator pool.
                    del x, out, logits, cache, snapshot, tensors
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
                    continue
                if timing_probe:
                    first_call_done = True
                    _check_timed_output(out)
                    if body.get("family") in {
                        "frozen_text_generation",
                        "lambada_generation",
                    } and isinstance(x, dict):
                        from kacobench.evaluation.l3.generation_timing import (
                            check_timed_generation_length,
                        )

                        check_timed_generation_length(out, x)
                    # Timing returns only elapsed time; quality runs independently.
                    P.send_control(
                        stream,
                        P.MsgType.RUN_RESULT,
                        {"elapsed_ms": elapsed, "family": body["family"]},
                    )
                    continue
                stat = R.reduce_output(body["family"], out, rows=rows)
                if body["family"] == "mattergen_denoiser":
                    P.send_control(
                        stream,
                        P.MsgType.RUN_RESULT,
                        {
                            "elapsed_ms": elapsed,
                            "family": body["family"],
                        },
                    )
                    P.send_tensor_dict(stream, stat)
                    continue
            except Exception as exc:  # run crash / bad output = candidate failure
                import traceback

                P.send_control(
                    stream,
                    P.MsgType.RUN_ERR,
                    {"error": repr(exc), "trace": traceback.format_exc()[:4000]},
                )
                return 3
            P.send_control(
                stream,
                P.MsgType.RUN_RESULT,
                {"elapsed_ms": elapsed, "family": body["family"]},
            )
            P.send_tensor(stream, stat)
            continue
        # any other message post-READY is a protocol violation the candidate/peer caused
        raise P.ProtocolError(f"unexpected message {mt} in serve loop")


def _prepare_run_input(stream, body: dict, *, case_input, spec, device: str, dl: dict):
    """Build the input for one RUN, OFF the clock. Returns (x, rows) where rows is the per-packed-row
    reduction metadata (or None). Three sources:
      * body.input_source == "batch": the evaluator ships an unlabeled input tensor-dict (accuracy runs
        and generation timing) — a tensor frame follows the control frame.
      * body.input_source == "seed": token/vision TIMED run — the worker builds the input LOCALLY from
        the streamed per-index seed via the SAME builder the in-process path uses (zero per-repeat
        transport, so no timing asymmetry).
    ``rows`` (cont-logprob / greedy-match families) rides the JSON body — INPUT-side only (ctx_len /
    cont_len / whole_ids), never gold."""
    import torch

    rows = body.get("rows")
    source = body.get("input_source")
    if source == "batch":
        if body.get("family") == "frozen_weather_rollout" or body.get(
            "transformer_phase"
        ) in {
            "prefill",
            "decode",
            "decode_completion",
        }:
            tensors = P.recv_tensor_dict_frames(stream, body.get("tensor_keys"), **dl)
        else:
            tensors = P.recv_tensor_dict(stream, **dl)
        transformer_phase = body.get("transformer_phase")
        if transformer_phase in {"prefill", "decode", "decode_completion"}:
            return _prepare_transformer_phase_quality_input(
                tensors,
                case_input,
                phase=(
                    "decode"
                    if transformer_phase == "decode_completion"
                    else transformer_phase
                ),
                state_adapter=body.get("state_adapter"),
                device=device,
            ), rows
        if (
            body.get("family") in {"frozen_text_generation", "lambada_generation"}
            and body.get("timed")
            and (case_input.get("phase") in {"prefill", "decode"})
        ):
            return _prepare_dense_phase_timed_input(
                tensors, case_input, device=device
            ), rows
        # The evaluator enforces each family's batch key allow-list before sending
        # (candidate_proxy.BATCH_INPUT_KEYS); the worker only restores the wire layout.
        if body.get("family") == "frozen_weather_rollout":
            tensors["climates"] = torch.stack(
                [tensors.pop(f"climates_{i}") for i in range(4)],
                dim=1,
            )
        ci = dict(case_input)
        for k, v in tensors.items():
            ci[k] = v.to(device)
        if (
            body.get("timed")
            and body.get("timed_kind") != "text_quality_generate"
            and (body.get("family") in ("lambada_generation", "frozen_text_generation"))
        ):
            gk = dict(ci.get("gen_kwargs") or {})
            _budget = gk.get("max_new_tokens")
            if _budget is not None:
                gk["min_new_tokens"] = int(_budget)
                ci["gen_kwargs"] = gk
        # candidate forward() receives the same shallow-copied prototype the in-process path builds
        return ci, rows
    if source == "seed":
        # token/vision local build from the per-index secret seed (matches evaluator baseline inputs)
        seed = int(body["seed"])
        x = _build_timed_input_local(case_input, spec, body, seed=seed, device=device)
        return x, rows
    raise P.ProtocolError(f"unknown RUN input_source {source!r}")


def _prepare_transformer_phase_quality_input(
    tensors: dict[str, Any],
    case_input: dict[str, Any],
    *,
    phase: str,
    state_adapter: str | None,
    device: str,
):
    """Validate a batch's derived-public prompt/state and rebuild candidate-local state."""
    import torch
    from kacobench.evaluation.cache_compat import (
        official_cache_snapshot_from_tensors,
        rebuild_official_transformer_cache,
    )

    if type(tensors) is not dict:
        raise P.ProtocolError(
            "Transformer phase quality input must be a tensor dictionary"
        )
    ids = tensors.get("input_ids")
    if (
        type(ids) is not torch.Tensor
        or ids.dtype is not torch.int64
        or ids.layout is not torch.strided
        or ids.dim() != 2
        or ids.shape[0] < 1
        or ids.shape[1] < 1
        or not ids.is_contiguous()
        or bool((ids < 0).any())
    ):
        raise P.ProtocolError("Transformer phase quality input_ids ABI differs")
    ci = dict(case_input)
    ci.update(
        {
            "input_ids": ids.to(device),
            "_timing_phase": phase,
        }
    )
    cache_tensors = {
        key: value.to(device)
        for key, value in tensors.items()
        if key.startswith("cache_")
    }
    if phase == "prefill":
        mask = tensors.get("attention_mask")
        if (
            set(tensors) != {"input_ids", "attention_mask"}
            or state_adapter is not None
            or type(mask) is not torch.Tensor
            or mask.dtype not in (torch.int32, torch.int64, torch.bool)
            or mask.layout is not torch.strided
            or mask.shape != ids.shape
            or not mask.is_contiguous()
            or bool(((mask != 0) & (mask != 1)).any())
        ):
            raise P.ProtocolError(
                "Transformer prefill quality input must not carry cache state"
            )
        ci["attention_mask"] = mask.to(device)
        from kacobench.evaluation.l3.transformer_phase_protocol import (
            _position_ids_from_mask,
        )

        ci["position_ids"] = _position_ids_from_mask(
            ci["attention_mask"], width=int(ids.shape[1])
        )
        return ci
    expected_keys = {"input_ids"} | set(cache_tensors)
    if "attention_mask" in tensors:
        expected_keys.add("attention_mask")
    if ids.shape[1] != 1 or set(tensors) != expected_keys:
        raise P.ProtocolError("Transformer decode quality input/state schema differs")
    try:
        snapshot = official_cache_snapshot_from_tensors(
            str(state_adapter), cache_tensors, expected_batch=int(ids.shape[0])
        )
        cache = rebuild_official_transformer_cache(snapshot, case_input["module"])
    except Exception as exc:
        raise P.ProtocolError(
            f"Transformer decode derived-public state rejected: {exc}"
        ) from exc
    ci["official_cache_snapshot"] = snapshot
    ci["_prebuilt_candidate_cache"] = cache
    if "attention_mask" in tensors:
        from kacobench.evaluation.l3.transformer_phase_protocol import (
            _position_ids_from_mask,
        )

        mask = tensors["attention_mask"]
        if (
            type(mask) is not torch.Tensor
            or mask.dtype not in (torch.int32, torch.int64, torch.bool)
            or mask.layout is not torch.strided
            or mask.dim() != 2
            or mask.shape[0] != ids.shape[0]
            or not mask.is_contiguous()
            or bool(((mask != 0) & (mask != 1)).any())
        ):
            raise P.ProtocolError("Transformer decode attention_mask ABI differs")
        for entry in snapshot.payload:
            if snapshot.adapter in {"qwen3_5_hybrid", "granite_hybrid"}:
                if entry[0] == "linear":
                    continue
                key = entry[1]
            else:
                key = entry[0]
            axis = 1 if snapshot.adapter == "qwen_legacy_tuple" else -2
            if mask.shape[1] != key.shape[axis] + 1:
                raise P.ProtocolError(
                    "Transformer decode attention_mask/cache length differs"
                )
        ci["attention_mask"] = mask.to(device)
        ci["position_ids"] = _position_ids_from_mask(ci["attention_mask"], width=1)
    return ci


def _prepare_dense_phase_timed_input(
    tensors: dict[str, Any], case_input: dict[str, Any], *, device: str
):
    """Prepare a label-free Transformer prefill/decode timing carrier off-clock."""
    import torch
    from kacobench.evaluation.cache_compat import (
        snapshot_official_transformer_cache,
    )

    phase = str(case_input.get("phase"))
    expected = (
        {"input_ids", "attention_mask"}
        if phase == "prefill"
        else {"context_ids", "input_ids"}
    )
    if type(tensors) is not dict or set(tensors) != expected:
        raise P.ProtocolError(
            f"dense {phase} timing accepts exactly {sorted(expected)}"
        )
    for name, value in tensors.items():
        if (
            type(value) is not torch.Tensor
            or value.dtype is not torch.int64
            or value.layout is not torch.strided
            or value.dim() != 2
            or value.shape[0] != 1
            or value.numel() == 0
            or not value.is_contiguous()
            or bool((value < 0).any())
        ):
            raise P.ProtocolError(
                f"dense {phase} {name} must be contiguous nonnegative int64 [1,S]"
            )

    ci = dict(case_input)
    if phase == "prefill":
        ids, mask = tensors["input_ids"], tensors["attention_mask"]
        if ids.shape != mask.shape or bool(((mask != 0) & (mask != 1)).any()):
            raise P.ProtocolError(
                "dense prefill attention_mask must be binary and match input_ids"
            )
        ci["input_ids"] = ids.to(device)
        ci["attention_mask"] = mask.to(device)
        ci["_timing_phase"] = "prefill"
        return ci

    context, step = tensors["context_ids"], tensors["input_ids"]
    if int(context.shape[1]) < 1 or tuple(step.shape) != (1, 1):
        raise P.ProtocolError("dense decode context/step geometry differs")
    module = case_input["module"]
    with torch.no_grad():
        output = module(context.to(device), use_cache=True)
    cache = getattr(output, "past_key_values", None)
    if cache is None:
        raise P.ProtocolError("dense prefill did not return past_key_values")
    ci["input_ids"] = step.to(device)
    ci["official_cache_snapshot"] = snapshot_official_transformer_cache(cache, module)
    ci["position_offset"] = int(context.shape[1])
    ci["kv_len"] = int(context.shape[1])
    ci["attention_mask"] = torch.ones(
        (1, int(context.shape[1]) + 1),
        dtype=torch.int64,
        device=device,
    )
    ci["position_ids"] = torch.full(
        (1, 1),
        int(context.shape[1]),
        dtype=torch.int64,
        device=device,
    )
    ci["_timing_phase"] = "decode"
    return ci


def _build_timed_input_local(case_input, spec, body: dict, *, seed: int, device: str):
    """Rebuild the i-th TIMED input locally from the secret seed, identically to the in-process
    timing path (so the candidate sees the SAME values the evaluator's baseline saw at this index —
    fair timing), WITHOUT any per-repeat tensor transport. Delegates to the shared timing-input
    builders keyed by the family's timing kind carried in the body.

    ``timed_shape`` (from the body) is the representative TIMED batch shape the evaluator measured its
    baseline over — a SHAPE ONLY (e.g. ``[1, 47]`` token / ``[1, 3, 224, 224]`` pixel), never content.
    The evaluator derives it from a scored example's length, but a sequence length is not a label, so
    shipping the shape leaks nothing while making the candidate time the SAME-shaped forward as the
    baseline (the prototype placeholder in ``case_input`` may be a different length). Absent -> fall
    back to the resident prototype's shape."""
    import torch
    from kacobench.evaluation.l3.token_reroll import fresh_token_ids_like

    kind = body.get("timed_kind")
    timed_shape = body.get("timed_shape")
    if kind == "token":
        if timed_shape is not None:
            step_proto = torch.zeros(
                tuple(int(d) for d in timed_shape), dtype=torch.long, device=device
            )
        else:
            step_proto = _recv_or_proto(case_input, body)
        ids = fresh_token_ids_like(
            step_proto, case_input, secret_seed=seed, device=device
        )
        ci = dict(case_input)
        ci["input_ids"] = ids
        return ci
    if kind == "pixel":
        rep = case_input["pixel_values"]
        shape = (
            tuple(int(d) for d in timed_shape)
            if timed_shape is not None
            else tuple(rep.shape)
        )
        g = torch.Generator(device=device).manual_seed(seed)
        pv = torch.randn(*shape, generator=g, device=device).to(dtype=rep.dtype)
        ci = dict(case_input)
        ci["pixel_values"] = pv
        return ci
    if kind == "retrieval_tokens":
        shape = tuple(int(d) for d in (timed_shape or case_input["input_ids"].shape))
        if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
            raise P.ProtocolError("retrieval_tokens timed_shape must be positive [B,S]")
        vocab = int((case_input.get("model_config") or {}).get("vocab_size", 0))
        if vocab <= 0:
            raise P.ProtocolError("retrieval_tokens needs a positive frozen vocab_size")
        generator = torch.Generator(device=device).manual_seed(seed)
        ids = torch.randint(
            0, vocab, shape, generator=generator, dtype=torch.long, device=device
        )
        ci = dict(case_input)
        ci["input_ids"] = ids
        ci["attention_mask"] = torch.ones_like(ids)
        if "token_type_ids" in ci:
            ci["token_type_ids"] = torch.zeros_like(ids)
        return ci
    raise P.ProtocolError(f"unknown timed_kind {kind!r} for local build")


def _recv_or_proto(case_input, body: dict):
    """The step prototype ids for token timing: the placeholder in case_input (shape-only). The
    evaluator streams only the SEED; the shape comes from the resident prototype."""
    return case_input["input_ids"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--fd",
        type=int,
        default=-1,
        help="inherited socket fd (dev/in-process transport)",
    )
    ap.add_argument(
        "--sock-path",
        default="",
        help="AF_UNIX socket path to connect to (attested "
        "transport; sudo closes inherited fds so the jail cannot inherit a socketpair fd)",
    )
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--deadline-s",
        type=float,
        default=0.0,
        help="absolute wall-clock deadline (0=off)",
    )
    args = ap.parse_args(argv)

    if args.sock_path:
        sock, stream, set_timeout = _socket_stream_connect(args.sock_path)
    elif args.fd >= 0:
        sock, stream, set_timeout = _socket_stream(args.fd)
    else:
        raise SystemExit("candidate worker needs --sock-path or --fd")

    # PURE-HARNESS READY: sent BEFORE importing the submission or running any candidate code.
    P.send_control(stream, P.MsgType.READY, {"pid": os.getpid()})

    if args.deadline_s and args.deadline_s > 0:
        start = time.monotonic()
        deadline_fn = lambda: args.deadline_s - (time.monotonic() - start)  # noqa: E731
    else:
        deadline_fn = None

    try:
        rc = _serve(stream, set_timeout, device=args.device, deadline_fn=deadline_fn)
    except (P.ProtocolError, P.DeadlineExceeded) as exc:
        # post-READY protocol/deadline fault: candidate/peer caused it -> non-zero (proxy classifies)
        print(f"candidate worker protocol/deadline fault: {exc!r}", file=sys.stderr)
        rc = 4
    except Exception as exc:  # unexpected worker crash post-READY -> candidate failure
        import traceback

        print(
            f"candidate worker crashed: {exc!r}\n{traceback.format_exc()}",
            file=sys.stderr,
        )
        rc = 5
    finally:
        try:
            stream.flush()
        except Exception:
            pass
        try:
            sock.close()
        except Exception:
            pass
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
