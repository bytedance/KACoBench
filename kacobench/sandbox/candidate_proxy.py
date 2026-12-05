# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kacobench.sandbox.candidate_proxy — the trusted-evaluator side of the L3 candidate process boundary.

The maintainer supervisor launches the candidate worker (nsjail, setuid down to kacograder) and connects
to it over an AF_UNIX FILESYSTEM socket in the worker's staged cwd (attested), or over an inherited
socketpair fd (dev-degrade). ``sudo`` closes inherited fds before exec'ing nsjail, so the attested path
CANNOT use an inherited fd — see :func:`launch_candidate_worker`. This module wraps the evaluator's end
and exposes a ``CandidateProxy`` whose internal methods stand in for in-worker construction /
``solution.forward`` so the L3 grader swaps them with minimal change:

  * ``build(meta, case_root, ...)``           -> drives BUILD in the worker (once).
  * ``run_accuracy(family, case_input, rows)`` -> one UNTIMED forward; returns the reduced statistic.
  * ``run_timed(family, kind, seed, ...)``     -> one TIMED forward; returns elapsed_ms only.

PHASE-BASED ERROR CLASSIFICATION (the load-bearing rule):
  * BEFORE the worker reaches READY (launch, nsjail/sudo setuid, fd pass, handshake) -> InfraError.
  * AFTER READY -> a worker socket drop / malformed frame (ProtocolError) / read timeout
    (DeadlineExceeded) / non-zero exit / BUILD_ERR / RUN_ERR is a CANDIDATE failure (raised as
    :class:`CandidateWorkerFailed`). A hostile submission that drops the socket / hangs / exits cannot
    launder itself into InfraError.

The evaluator NEVER hands the worker labels, the full eval set, the future timing prompts/seeds, or the
generation prompt bank. Per RUN it sends only: the sanitized meta (BUILD), the current unlabeled batch
or a build seed, and INPUT-side reduction metadata (ctx_len/cont_len — never gold). Secrets ride the
private socket or stay evaluator-side; NONE are in the worker argv (``/proc/<pid>/cmdline`` is often
world-readable).
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
import time
from typing import Any

from kacobench.evaluation.l3.families import L3_FAMILIES
from kacobench.sandbox import candidate_ipc as P
from kacobench.sandbox import staging as S


class CandidateWorkerFailed(RuntimeError):
    """A post-READY worker fault attributable to the candidate: socket drop, malformed/late frame,
    non-zero exit, BUILD_ERR / RUN_ERR. The caller scores it as a candidate contract failure (0),
    NEVER InfraError. Carries the worker's reported reason when available."""


class CandidateWorkerInfra(RuntimeError):
    """A PRE-READY failure: worker launch, nsjail/sudo setuid, fd pass, or the READY handshake never
    completed. The candidate has not run; the caller raises InfraError (never a candidate verdict)."""


class UnexpectedWorkerInput(RuntimeError):
    """The EVALUATOR tried to ship a batch tensor outside its family's allow-list (or for an unknown
    family). Raised before anything is sent. This is broken evaluator wiring, never a candidate
    verdict."""


# LABEL-ISOLATION GUARD. The only tensor keys the evaluator may ship to the candidate worker on the
# batch paths (run_accuracy / run_timed_batch), per L3 family. It is checked
# right before the tensors are serialized and fails closed on an unknown family or any extra key, so
# a label/reference/scorer tensor can never cross the process boundary by accident. Absent keys are
# allowed (e.g. Whisper's optional attention_mask). The split Transformer phase calls
# (run_transformer_phase / run_transformer_decode_completion) ship the public prompt + official cache
# state and are not covered by this table.
# Each family's allow-list is its ``batch_input_keys`` in kacobench.evaluation.l3.families.
BATCH_INPUT_KEYS: dict[str, frozenset[str]] = {
    name: family.batch_input_keys for name, family in L3_FAMILIES.items()
}


def _batch_wire_tensors(family: str, tensors: dict) -> dict:
    """Enforce the family's batch allow-list, then shape the dict for the wire."""
    allowed = BATCH_INPUT_KEYS.get(family)
    if allowed is None:
        raise UnexpectedWorkerInput(
            f"no batch input allow-list for L3 family {family!r}; refusing to send"
        )
    unexpected = sorted(set(tensors) - allowed)
    if unexpected:
        raise UnexpectedWorkerInput(
            f"{family} batch carries keys outside its allow-list: {unexpected}"
        )
    if family != "frozen_weather_rollout":
        return tensors
    # The four-horizon climates tensor exceeds one 256 MiB frame. Ship each
    # horizon separately; the worker restores the exact original input.
    result = {key: value for key, value in tensors.items() if key != "climates"}
    result.update(
        {
            f"climates_{i}": value.contiguous()
            for i, value in enumerate(tensors["climates"].unbind(dim=1))
        }
    )
    return result


def _worker_launch_argv(
    cfg: S.ContainmentConfig, *, inner_argv: list[str], cwd: str, jail_env: dict
) -> list[str]:
    """nsjail launch argv for the worker. The attested transport is an AF_UNIX FILESYSTEM socket in the
    staged cwd (see :func:`launch_candidate_worker`), NOT an inherited fd — ``sudo`` closes inherited
    fds >= 2 before exec'ing nsjail (no ``closefrom_override`` in the provisioned sudoers), so ``--pass_fd`` on
    an inherited socketpair fd cannot work. Because nsjail runs with ``--chroot /`` + host mount ns, the
    staged socket path is reachable in-jail and the kacograder UID connects to it. So this is just
    ``staging.worker_argv`` verbatim; no ``--pass_fd`` splice. Dev-degrade returns the inner argv."""
    if not cfg.attestable:
        return list(inner_argv)
    return S.worker_argv(cfg, inner_argv=inner_argv, cwd=cwd, jail_env=jail_env)


class CandidateProxy:
    """Evaluator-side handle to one candidate worker. Launched by :func:`launch_candidate_worker`."""

    def __init__(
        self,
        proc: subprocess.Popen,
        sock: socket.socket,
        *,
        deadline_s: float | None,
        device: str,
        worker_submission_path: str | None = None,
        worker_case_root: str | None = None,
    ) -> None:
        self._proc = proc
        self._sock = sock
        self._sock.setblocking(True)
        self._stream = sock.makefile("rwb", buffering=0)
        self._device = device
        self._closed = False
        # The paths the WORKER must use — always inside the worker's own staged cwd, NEVER the
        # maintainer's original submission / case / repo paths. A hostile submission cannot read the
        # maintainer filesystem (the paths never cross the IPC boundary) and, under a real kacograder
        # UID, could not read the maintainer's 0700 answer tree anyway. ``worker_submission_path`` is the
        # staged submission copy; ``worker_case_root`` is a neutral staging root that holds NO labels /
        # case data (the token L3 checkpoint builders ignore it — they load from the public cache).
        self.worker_submission_path = worker_submission_path
        self.worker_case_root = worker_case_root
        if deadline_s and deadline_s > 0:
            self._start = time.monotonic()
            self._deadline_s = float(deadline_s)
        else:
            self._start = None
            self._deadline_s = None

    # -- deadline plumbing shared with the ipc layer (absolute, anti slow-drip) --
    def _dl(self) -> dict:
        if self._deadline_s is None:
            return {}

        def remaining() -> float:
            return self._deadline_s - (time.monotonic() - self._start)

        def set_timeout(sec: float) -> None:
            self._sock.settimeout(max(0.001, float(sec)))

        return {"deadline": remaining, "set_timeout": set_timeout}

    def _recv_control(self):
        try:
            return P.recv_control(self._stream, **self._dl())
        except (P.ProtocolError, P.DeadlineExceeded, OSError) as exc:
            # OSError covers BrokenPipeError / ConnectionResetError / a closed fd — a hostile or dead
            # worker dropping the socket post-READY is a CANDIDATE failure, not infra.
            raise CandidateWorkerFailed(
                f"worker IPC fault (post-READY): {exc!r}"
            ) from exc

    def _recv_tensor(self):
        try:
            return P.recv_tensor(self._stream, **self._dl())
        except (P.ProtocolError, P.DeadlineExceeded, OSError) as exc:
            raise CandidateWorkerFailed(f"worker tensor IPC fault: {exc!r}") from exc

    def _recv_tensor_dict(self):
        try:
            return P.recv_tensor_dict(self._stream, **self._dl())
        except (P.ProtocolError, P.DeadlineExceeded, OSError) as exc:
            raise CandidateWorkerFailed(
                f"worker tensor-dict IPC fault: {exc!r}"
            ) from exc

    def _send(self, mt, body=None):
        try:
            P.send_control(self._stream, mt, body)
        except (P.ProtocolError, OSError) as exc:
            raise CandidateWorkerFailed(
                f"worker channel broken on send: {exc!r}"
            ) from exc

    # -- lifecycle --
    def build(
        self,
        *,
        submission_path: str,
        meta: dict,
        case_root: str,
        offline: bool,
        prep_timeout_s: float | None,
        public_build_scalars: dict | None = None,
    ) -> None:
        """Drive BUILD once. Import/build crash or prep timeout -> CandidateWorkerFailed.

        The proxy ITSELF forces the candidate-facing meta projection (``submission_meta``) — it does
        NOT trust the caller to have sanitized it. This is defense-in-depth: even if a caller passed the
        full private meta, the worker only ever receives the fail-closed allow-list projection (no
        ``eval`` recipe, ``seed``, ``split_seed``, nested oracle fields, etc.). The worker rebuilds the
        case_input from THIS sanitized meta, so the scored-example identity + private seeds never cross.

        ``public_build_scalars`` are NON-SECRET decode-policy values the sanitized meta strips but the
        candidate already sees in-process (``gen_kwargs`` = the shared greedy decode policy, part of the
        PROBLEM; ``phase``/``kv_len``). They are overlaid onto the worker-rebuilt case_input so
        generation shapes match. They carry NO labels/seed/eval identity."""
        from kacobench.case_spec import submission_meta

        sanitized = submission_meta(meta)
        self._send(
            P.MsgType.BUILD,
            {
                "submission_path": submission_path,
                "meta": sanitized,
                "case_root": case_root,
                "offline": offline,
                "prep_timeout_s": prep_timeout_s,
                "public_build_scalars": public_build_scalars or {},
            },
        )
        mt, body = self._recv_control()
        if mt == P.MsgType.BUILD_ERR:
            raise CandidateWorkerFailed(
                f"candidate build failed: {body.get('error')}\n{body.get('trace') or ''}".rstrip()
            )
        if mt != P.MsgType.BUILD_OK:
            raise CandidateWorkerFailed(f"expected BUILD_OK/BUILD_ERR, got {mt}")

    def build_l1(
        self,
        *,
        public_meta: dict,
        candidate_build_input: dict,
        prep_timeout_s: float | None,
        retain_run_inputs: bool = False,
    ) -> None:
        """Import/build an L1 candidate with only its public current input.

        The evaluator has already projected and cloned ``candidate_build_input``.
        Oracle data, the master seed, generator state, and accuracy policy are
        not arguments to this method and therefore cannot enter the worker IPC.
        """

        if not self.worker_submission_path:
            raise CandidateWorkerInfra("L1 worker has no staged submission path")
        descriptor, tensors = P.pack_tensor_tree(candidate_build_input)
        self._send(
            P.MsgType.BUILD,
            {
                "mode": "l1",
                "submission_path": self.worker_submission_path,
                "meta": public_meta,
                "prep_timeout_s": prep_timeout_s,
                "input_tree": descriptor,
                "retain_run_inputs": retain_run_inputs,
            },
        )
        try:
            P.send_tensor_tree_frames(self._stream, tensors)
        except (P.ProtocolError, OSError) as exc:
            raise CandidateWorkerFailed(
                f"channel broken sending L1 build input: {exc!r}"
            ) from exc
        mt, body = self._recv_control()
        if mt == P.MsgType.BUILD_ERR:
            raise CandidateWorkerFailed(
                f"candidate build failed: {body.get('error')}\n{body.get('trace') or ''}".rstrip()
            )
        if mt != P.MsgType.BUILD_OK:
            raise CandidateWorkerFailed(f"expected BUILD_OK/BUILD_ERR, got {mt}")

    def _run_l1(
        self,
        candidate_runtime_input: dict,
        *,
        expected_output: Any,
        timed: bool,
    ) -> tuple[Any, float | None]:
        """Run one L1 call under a reference-derived receive budget."""

        descriptor, tensors = P.pack_tensor_tree(candidate_runtime_input)
        self._send(
            P.MsgType.RUN,
            {
                "mode": "l1",
                "timed": bool(timed),
                "input_tree": descriptor,
            },
        )
        try:
            P.send_tensor_tree_frames(self._stream, tensors)
        except (P.ProtocolError, OSError) as exc:
            raise CandidateWorkerFailed(
                f"channel broken sending L1 run input: {exc!r}"
            ) from exc
        mt, body = self._recv_control()
        if mt == P.MsgType.RUN_ERR:
            raise CandidateWorkerFailed(f"candidate run failed: {body.get('error')}")
        if mt != P.MsgType.RUN_RESULT:
            raise CandidateWorkerFailed(f"expected RUN_RESULT/RUN_ERR, got {mt}")
        try:
            output_tree = body.get("output_tree")
            budget = P.validate_output_tree_descriptor(output_tree, expected_output)
            output = P.recv_tensor_tree(
                self._stream, output_tree, max_total_bytes=budget, **self._dl()
            )
            elapsed = body.get("elapsed_ms")
            if timed and not isinstance(elapsed, (int, float)):
                raise P.ProtocolError("timed L1 result is missing elapsed_ms")
            if not timed and elapsed is not None:
                raise P.ProtocolError(
                    "untimed L1 result unexpectedly contains elapsed_ms"
                )
            return output, None if elapsed is None else float(elapsed)
        except (P.ProtocolError, P.DeadlineExceeded, OSError) as exc:
            self._abort_worker()
            raise CandidateWorkerFailed(f"worker L1 output IPC fault: {exc!r}") from exc

    def run_l1(self, candidate_runtime_input: dict, *, expected_output: Any) -> Any:
        """Run one untimed L1 call under a reference-derived receive budget."""

        output, _elapsed = self._run_l1(
            candidate_runtime_input,
            expected_output=expected_output,
            timed=False,
        )
        return output

    def run_l1_timed(
        self,
        candidate_runtime_input: dict,
        *,
        expected_output: Any,
    ) -> tuple[Any, float]:
        """Time only ``solution.forward`` in the existing isolated L1 worker."""

        output, elapsed = self._run_l1(
            candidate_runtime_input,
            expected_output=expected_output,
            timed=True,
        )
        if elapsed is None:  # fail closed even if a type checker cannot infer it
            raise CandidateWorkerFailed("timed L1 call returned no elapsed_ms")
        return output, elapsed

    def build_l2(
        self,
        *,
        public_meta: dict,
        build_input: dict,
        precision: dict,
        prep_timeout_s: float | None,
        label: str,
    ) -> None:
        """Construct a fresh formal L2 solution for one source/depth input.

        ``build_input`` is the public construction view (fixed tensors and a placeholder
        activation); references, INT8 records and thresholds stay in the evaluator."""

        if not self.worker_submission_path:
            raise CandidateWorkerInfra("L2 worker has no staged submission path")
        descriptor, tensors = P.pack_tensor_tree(build_input)
        self._send(
            P.MsgType.BUILD,
            {
                "mode": "l2",
                "submission_path": self.worker_submission_path,
                "meta": public_meta,
                "prep_timeout_s": prep_timeout_s,
                "precision": precision,
                "label": label,
                "input_tree": descriptor,
            },
        )
        try:
            P.send_tensor_tree_frames(self._stream, tensors)
        except (P.ProtocolError, OSError) as exc:
            raise CandidateWorkerFailed(
                f"channel broken sending L2 build input: {exc!r}"
            ) from exc
        mt, body = self._recv_control()
        if mt == P.MsgType.BUILD_ERR:
            raise CandidateWorkerFailed(
                f"candidate build failed: {body.get('error')}\n{body.get('trace') or ''}".rstrip()
            )
        if mt != P.MsgType.BUILD_OK:
            raise CandidateWorkerFailed(f"expected BUILD_OK/BUILD_ERR, got {mt}")

    def _recv_l2_result(
        self, expected_output: Any, *, exact_shape: bool = True
    ) -> tuple[Any, dict]:
        """Receive one L2 output. ``exact_shape`` requires the reference's shape and structure (scored
        calls); otherwise any tensor tree up to a size bound derived from the reference is accepted
        (warmup and cache-probe calls use synthetic activations, and some outputs have a
        data-dependent length)."""
        mt, body = self._recv_control()
        if mt == P.MsgType.RUN_ERR:
            raise CandidateWorkerFailed(f"candidate run failed: {body.get('error')}")
        if mt != P.MsgType.RUN_RESULT or body.get("family") != "l2":
            raise CandidateWorkerFailed(f"expected an L2 RUN_RESULT/RUN_ERR, got {mt}")
        try:
            output_tree = body.get("output_tree")
            if exact_shape:
                budget = P.validate_output_tree_descriptor(output_tree, expected_output)
            else:
                # L2 references are single tensors; allow a few times their raw size.
                reference_bytes = (
                    int(expected_output.numel()) * 8
                    if hasattr(expected_output, "numel")
                    else 0
                )
                budget = min(P.MAX_TREE_TOTAL_BYTES, max(4 * reference_bytes, 64 << 20))
                if (
                    P.validate_tensor_tree_descriptor(output_tree)["declared_nbytes"]
                    > budget
                ):
                    raise P.ProtocolError("L2 output exceeds its size bound")
            output = P.recv_tensor_tree(
                self._stream, output_tree, max_total_bytes=budget, **self._dl()
            )
        except (P.ProtocolError, P.DeadlineExceeded, OSError) as exc:
            self._abort_worker()
            raise CandidateWorkerFailed(f"worker L2 output IPC fault: {exc!r}") from exc
        return output, body

    def run_l2(
        self,
        candidate_input: dict,
        *,
        expected_output: Any,
        label: str,
        retain: bool = False,
        exact_shape: bool = True,
    ) -> Any:
        """One untimed L2 forward. ``retain`` keeps this input object for the timing call;
        ``exact_shape=False`` for unscored calls on synthetic activations."""

        descriptor, tensors = P.pack_tensor_tree(candidate_input)
        self._send(
            P.MsgType.RUN,
            {
                "mode": "l2",
                "action": "call",
                "retain": bool(retain),
                "label": label,
                "input_tree": descriptor,
            },
        )
        try:
            P.send_tensor_tree_frames(self._stream, tensors)
        except (P.ProtocolError, OSError) as exc:
            raise CandidateWorkerFailed(
                f"channel broken sending L2 run input: {exc!r}"
            ) from exc
        output, _body = self._recv_l2_result(expected_output, exact_shape=exact_shape)
        return output

    def time_l2(
        self, *, n_warmup: int, n_repeat: int, expected_output: Any
    ) -> tuple[dict, Any]:
        """Time the candidate on the retained input inside the worker; return the timing summary
        and the output of the last timed call."""

        self._send(
            P.MsgType.RUN,
            {
                "mode": "l2",
                "action": "time",
                "n_warmup": int(n_warmup),
                "n_repeat": int(n_repeat),
            },
        )
        output, body = self._recv_l2_result(expected_output)
        timing = body.get("timing")
        if not isinstance(timing, dict) or not isinstance(
            timing.get("median_ms"), (int, float)
        ):
            raise CandidateWorkerFailed("L2 timing result has no median_ms")
        return timing, output

    def run_accuracy(
        self, *, family: str, case_input_tensors: dict, rows: list | None
    ) -> Any:
        """One UNTIMED accuracy forward on the shipped unlabeled batch. Returns the reduced statistic
        tensor (worker-reduced; never raw logits)."""
        case_input_tensors = _batch_wire_tensors(family, case_input_tensors)
        tensor_keys = (
            sorted(case_input_tensors) if family == "frozen_weather_rollout" else None
        )
        self._send(
            P.MsgType.RUN,
            {
                "family": family,
                "input_source": "batch",
                "timed": False,
                "rows": rows,
                "tensor_keys": tensor_keys,
            },
        )
        try:
            if tensor_keys is None:
                P.send_tensor_dict(self._stream, case_input_tensors)
            else:
                P.send_tensor_dict_frames(self._stream, case_input_tensors, tensor_keys)
        except (P.ProtocolError, OSError) as exc:
            raise CandidateWorkerFailed(
                f"channel broken sending accuracy batch: {exc!r}"
            ) from exc
        return self._await_run_result()

    def run_transformer_phase(
        self,
        *,
        family: str,
        phase: str,
        case_input_tensors: dict,
        state_adapter: str | None = None,
    ) -> tuple[dict, str, float | None]:
        """One untimed quality call for a split Transformer phase.

        Public prompt/state tensors cross as safetensors.  The worker returns only last-token logits
        and the updated official cache snapshot; no scorer state or reference label is exposed.
        """
        if phase not in {"prefill", "decode"}:
            raise CandidateWorkerFailed(f"invalid Transformer phase {phase!r}")
        tensor_keys = sorted(case_input_tensors)
        self._send(
            P.MsgType.RUN,
            {
                "family": family,
                "input_source": "batch",
                "timed": False,
                "rows": None,
                "transformer_phase": phase,
                "state_adapter": state_adapter,
                "tensor_keys": tensor_keys,
            },
        )
        try:
            P.send_tensor_dict_frames(self._stream, case_input_tensors, tensor_keys)
        except (P.ProtocolError, OSError) as exc:
            raise CandidateWorkerFailed(
                f"channel broken sending Transformer phase tensors: {exc!r}"
            ) from exc
        mt, body = self._recv_control()
        if mt == P.MsgType.RUN_ERR:
            raise CandidateWorkerFailed(
                f"candidate phase run failed: {body.get('error')}"
            )
        if mt != P.MsgType.RUN_RESULT or body.get("result_kind") != "transformer_phase":
            raise CandidateWorkerFailed(
                f"invalid Transformer phase result control: {mt} {body}"
            )
        try:
            tensors = P.recv_tensor_dict_frames(
                self._stream,
                body.get("tensor_keys"),
                allow_run_error=True,
                **self._dl(),
            )
        except (P.ProtocolError, P.DeadlineExceeded, OSError) as exc:
            raise CandidateWorkerFailed(
                f"Transformer phase result transfer failed: {exc!r}"
            ) from exc
        if body.get("tensor_keys") != sorted(tensors):
            raise CandidateWorkerFailed(
                "Transformer phase result tensor keys differ from control"
            )
        adapter = body.get("state_adapter")
        elapsed_ms = body.get("elapsed_ms")
        if type(adapter) is not str:
            raise CandidateWorkerFailed(
                "Transformer phase result omitted state adapter"
            )
        return tensors, adapter, elapsed_ms

    def run_transformer_decode_completion(
        self,
        *,
        family: str,
        case_input_tensors: dict,
        state_adapter: str,
        generation_tokens: dict | None = None,
    ) -> tuple[Any, float | None]:
        """Run all candidate decode steps for one batch behind one IPC boundary.

        The evaluator sends exactly the reference-prefill cache and its current
        first token.  The worker keeps subsequent derived-public tokens/cache
        local and returns only the bounded generated-token carrier.  This avoids
        repeatedly exporting a growing cache while preserving one real
        candidate ``forward`` call per decode step.
        """
        tensor_keys = sorted(case_input_tensors)
        self._send(
            P.MsgType.RUN,
            {
                "family": family,
                "input_source": "batch",
                "timed": False,
                "rows": None,
                "transformer_phase": "decode_completion",
                "generation_tokens": generation_tokens,
                "state_adapter": state_adapter,
                "tensor_keys": tensor_keys,
            },
        )
        try:
            P.send_tensor_dict_frames(self._stream, case_input_tensors, tensor_keys)
        except (P.ProtocolError, OSError) as exc:
            raise CandidateWorkerFailed(
                f"channel broken sending Transformer decode state: {exc!r}"
            ) from exc
        mt, body = self._recv_control()
        if mt == P.MsgType.RUN_ERR:
            raise CandidateWorkerFailed(
                f"candidate decode completion failed: {body.get('error')}"
            )
        if (
            mt != P.MsgType.RUN_RESULT
            or body.get("result_kind") != "transformer_decode_completion"
        ):
            raise CandidateWorkerFailed(
                f"invalid Transformer decode completion control: {mt} {body}"
            )
        generated = self._recv_tensor()
        elapsed_ms = body.get("elapsed_ms")
        return generated, elapsed_ms

    def run_timed_seed(
        self,
        *,
        family: str,
        timed_kind: str,
        seed: int,
        timed_shape=None,
        rows: list | None = None,
    ):
        """One TIMED forward whose input the WORKER builds locally from ``seed`` (token/vision) — zero
        per-repeat tensor transport. ``timed_shape`` is the representative baseline batch SHAPE ONLY
        (e.g. token ``[1, S]`` / pixel ``[1, 3, H, W]``) — never content; a sequence length is not a
        label, so the candidate times the same-shaped forward the evaluator baseline measured. Returns
        elapsed_ms only."""
        self._send(
            P.MsgType.RUN,
            {
                "family": family,
                "input_source": "seed",
                "timed": True,
                "timed_kind": timed_kind,
                "seed": int(seed),
                "timed_shape": (list(timed_shape) if timed_shape is not None else None),
                "rows": rows,
            },
        )
        return self._await_run_result(timing_only=True)

    def run_timed_batch(
        self,
        *,
        family: str,
        timed_kind: str | None = None,
        case_input_tensors: dict,
        rows: list | None = None,
    ):
        """One TIMED forward on a shipped batch (generation: tiny prompt ids/mask). Returns
        elapsed_ms only."""
        case_input_tensors = _batch_wire_tensors(family, case_input_tensors)
        tensor_keys = (
            sorted(case_input_tensors) if family == "frozen_weather_rollout" else None
        )
        self._send(
            P.MsgType.RUN,
            {
                "family": family,
                "input_source": "batch",
                "timed": True,
                "timed_kind": timed_kind,
                "rows": rows,
                "tensor_keys": tensor_keys,
            },
        )
        try:
            if tensor_keys is None:
                P.send_tensor_dict(self._stream, case_input_tensors)
            else:
                P.send_tensor_dict_frames(self._stream, case_input_tensors, tensor_keys)
        except (P.ProtocolError, OSError) as exc:
            raise CandidateWorkerFailed(
                f"channel broken sending timed batch: {exc!r}"
            ) from exc
        return self._await_run_result(timing_only=True)

    def _await_run_result(self, *, timing_only: bool = False):
        mt, body = self._recv_control()
        if mt == P.MsgType.RUN_ERR:
            raise CandidateWorkerFailed(f"candidate run failed: {body.get('error')}")
        if mt != P.MsgType.RUN_RESULT:
            raise CandidateWorkerFailed(f"expected RUN_RESULT/RUN_ERR, got {mt}")
        if timing_only:
            return body.get("elapsed_ms")
        if body.get("family") == "mattergen_denoiser":
            stat = self._recv_tensor_dict()
        else:
            stat = self._recv_tensor()
        return stat

    def shutdown(self, *, timeout_s: float = 10.0) -> None:
        """Ask the worker to exit (freeing GPU) and reap it. Idempotent; never raises."""
        if self._closed:
            return
        self._closed = True
        try:
            P.send_control(self._stream, P.MsgType.SHUTDOWN)
            self._sock.settimeout(timeout_s)
            P.recv_control(self._stream)  # BYE (best effort)
        except Exception:
            pass
        try:
            self._proc.wait(timeout=timeout_s)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        for closer in (self._stream.close, self._sock.close):
            try:
                closer()
            except Exception:
                pass

    def _abort_worker(self) -> None:
        """Immediately tear down a worker whose output cannot be safely read."""

        if self._closed:
            return
        self._closed = True
        for closer in (self._stream.close, self._sock.close):
            try:
                closer()
            except Exception:
                pass
        try:
            self._proc.kill()
            self._proc.wait(timeout=5.0)
        except Exception:
            pass


def launch_candidate_worker(
    cfg: S.ContainmentConfig,
    *,
    cwd: str,
    jail_env: dict,
    device: str,
    deadline_s: float | None,
    runtime_python: str,
    worker_submission_path: str | None = None,
    worker_case_root: str | None = None,
    worker_module: str = "kacobench.sandbox.candidate_worker_main",
    proxy_class: type[CandidateProxy] = CandidateProxy,
) -> CandidateProxy:
    """Launch the candidate worker (nsjail setuid to kacograder in attested mode; run-as-self in dev) and
    complete the READY handshake. Any failure UP TO AND INCLUDING READY is CandidateWorkerInfra
    (pre-candidate-execution). Returns a live CandidateProxy on success.

    TRANSPORT (two paths, both no-secret-in-argv):
      * ATTESTED: an AF_UNIX FILESYSTEM socket at ``<cwd>/worker.sock``. The evaluator binds + listens;
        the worker connects by path. This is required because ``sudo`` closes inherited fds >= 2 before
        exec'ing nsjail (the provisioned sudoers has no ``closefrom_override``), so an inherited socketpair fd
        cannot survive into the jail. nsjail runs ``--chroot /`` + host mount ns, so the staged socket
        path is reachable in-jail and the kacograder UID can connect to it.
      * DEV-DEGRADE: an inherited ``socketpair`` fd (no sudo/nsjail in the path, so inheritance works).

    ``worker_submission_path`` / ``worker_case_root`` are the WORKER-side staged paths the proxy sends on
    BUILD — never the maintainer's original submission / case / repo paths. Recorded on the proxy."""
    if cfg.attestable:
        return _launch_via_unix_socket(
            cfg,
            cwd=cwd,
            jail_env=jail_env,
            device=device,
            deadline_s=deadline_s,
            runtime_python=runtime_python,
            worker_module=worker_module,
            worker_submission_path=worker_submission_path,
            worker_case_root=worker_case_root,
            proxy_class=proxy_class,
        )

    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    child_fd = child_sock.fileno()
    os.set_inheritable(child_fd, True)
    inner = [
        runtime_python,
        "-m",
        worker_module,
        "--fd",
        str(child_fd),
        "--device",
        device,
    ]
    if deadline_s and deadline_s > 0:
        inner += ["--deadline-s", str(float(deadline_s))]
    argv = _worker_launch_argv(cfg, inner_argv=inner, cwd=cwd, jail_env=jail_env)
    try:
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env=_dev_env(jail_env),
            pass_fds=(child_fd,),
            stdin=subprocess.DEVNULL,
        )
    except Exception as exc:
        parent_sock.close()
        child_sock.close()
        raise CandidateWorkerInfra(
            f"failed to launch candidate worker: {exc!r}"
        ) from exc
    child_sock.close()  # the child owns its end; close our copy so an EOF is seen if the worker dies
    parent_sock.setblocking(True)
    parent_sock.settimeout(min(60.0, deadline_s) if deadline_s else 60.0)
    try:
        stream = parent_sock.makefile("rwb", buffering=0)
        mt, body = P.recv_control(stream)
        if mt != P.MsgType.READY:
            raise CandidateWorkerInfra(f"worker did not send READY first (got {mt})")
    except CandidateWorkerInfra:
        _reap(proc)
        parent_sock.close()
        raise
    except Exception as exc:
        _reap(proc)
        parent_sock.close()
        raise CandidateWorkerInfra(f"worker READY handshake failed: {exc!r}") from exc
    # READY's 60s startup timeout must not become an implicit per-request limit.
    # Subsequent requests use the proxy deadline, when one was supplied.
    parent_sock.settimeout(None)
    return proxy_class(
        proc,
        parent_sock,
        deadline_s=deadline_s,
        device=device,
        worker_submission_path=worker_submission_path,
        worker_case_root=worker_case_root,
    )


def _launch_via_unix_socket(
    cfg: S.ContainmentConfig,
    *,
    cwd: str,
    jail_env: dict,
    device: str,
    deadline_s: float | None,
    runtime_python: str,
    worker_module: str,
    worker_submission_path,
    worker_case_root,
    proxy_class: type[CandidateProxy] = CandidateProxy,
) -> CandidateProxy:
    """Attested transport: bind + listen on a socket in a PRIVATE, unguessable subdir of the staged cwd,
    launch the jailed worker with ``--sock-path``, accept, VERIFY THE PEER UID via SO_PEERCRED, then
    complete READY.

    Integrity hardening: the listener accepts a connection and then verifies (via
    Linux ``SO_PEERCRED``) that the connecting process's UID is the configured grading UID (kacograder).
    A different local process that races to ``connect`` first — which could fail the run, impersonate the
    worker with forged stats/latency, or receive the current input — is REJECTED and the accept retried
    until the deadline. Defense in depth: the socket lives in a fresh 0711 subdir with a random name
    (traversable so the worker UID can reach the socket, but NOT listable — the nonce name is not
    enumerable), serial grading + the post-job UID sweep bound the race window, and READY must still
    arrive from the real jailed worker. The socket path is not a secret (it is under the staged cwd
    nsjail runs from), but the 0711 nonce dir + peer-UID check make a same-host hijack fail loud.
    Pre-READY failure -> CandidateWorkerInfra."""
    import pwd

    # resolve the expected worker UID (the configured grading user). Fail loud if unresolvable — we must
    # not accept an unverifiable peer in attestable mode.
    try:
        expected_uid = pwd.getpwnam(cfg.grading_user).pw_uid
    except Exception as exc:
        raise CandidateWorkerInfra(
            f"cannot resolve grading user {cfg.grading_user!r} for peer-UID verification: {exc!r}"
        ) from exc

    # a fresh 0711 subdir with a random (non-enumerable) name: the worker UID can TRAVERSE it to reach
    # the socket by exact path, but cannot LIST it (the nonce name is unguessable). The socket lives inside.
    # AF_UNIX paths are limited to ~108 bytes; a deep staging cwd (e.g. under a long run directory)
    # would not fit, so fall back to the system temp dir (host /tmp, visible in the --chroot / jail).
    sock_base = cwd
    if len(os.path.join(cwd, "_wsock_" + "0" * 16, "worker.sock")) > 100:
        sock_base = tempfile.gettempdir()
    sock_dir = os.path.join(sock_base, "_wsock_" + os.urandom(8).hex())
    os.makedirs(sock_dir, exist_ok=True)
    os.chmod(
        sock_dir, 0o711
    )  # traversable by the worker UID (so it can reach the socket) but not listable
    sock_path = os.path.join(sock_dir, "worker.sock")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        listener.bind(sock_path)
        os.chmod(
            sock_path, 0o666
        )  # the kacograder UID connects; the 0711 dir + peer check gate it
        listener.listen(1)
        listener.settimeout(min(60.0, deadline_s) if deadline_s else 60.0)
    except Exception as exc:
        listener.close()
        shutil.rmtree(sock_dir, ignore_errors=True)
        raise CandidateWorkerInfra(
            f"failed to bind worker socket {sock_path!r}: {exc!r}"
        ) from exc

    inner = [
        runtime_python,
        "-m",
        worker_module,
        "--sock-path",
        sock_path,
        "--device",
        device,
    ]
    if deadline_s and deadline_s > 0:
        inner += ["--deadline-s", str(float(deadline_s))]
    argv = _worker_launch_argv(cfg, inner_argv=inner, cwd=cwd, jail_env=jail_env)
    try:
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL)
    except Exception as exc:
        listener.close()
        shutil.rmtree(sock_dir, ignore_errors=True)
        raise CandidateWorkerInfra(
            f"failed to launch candidate worker: {exc!r}"
        ) from exc

    # accept loop: keep accepting until a peer whose UID == expected_uid connects, or the deadline / the
    # worker process death ends it. A wrong-UID peer is closed and we retry (it cannot occupy the slot).
    conn = None
    try:
        while True:
            try:
                cand_conn, _ = listener.accept()
            except socket.timeout as exc:
                _reap(proc)
                listener.close()
                raise CandidateWorkerInfra(
                    f"worker did not connect to {sock_path!r} before deadline"
                ) from exc
            peer_uid = _peer_uid(cand_conn)
            if peer_uid == expected_uid:
                conn = cand_conn
                break
            # wrong peer: reject and keep waiting for the real worker.
            try:
                cand_conn.close()
            except Exception:
                pass
            if (
                proc.poll() is not None
            ):  # the real worker already died -> no legitimate peer is coming
                listener.close()
                raise CandidateWorkerInfra(
                    f"worker process exited before a peer with UID {expected_uid} connected "
                    f"(saw peer UID {peer_uid})"
                )
    finally:
        listener.close()
        # The connection is established (or the launch failed); the socket file is no longer needed.
        shutil.rmtree(sock_dir, ignore_errors=True)
    conn.setblocking(True)
    conn.settimeout(min(60.0, deadline_s) if deadline_s else 60.0)
    try:
        stream = conn.makefile("rwb", buffering=0)
        mt, body = P.recv_control(stream)
        if mt != P.MsgType.READY:
            raise CandidateWorkerInfra(f"worker did not send READY first (got {mt})")
    except CandidateWorkerInfra:
        _reap(proc)
        conn.close()
        raise
    except Exception as exc:
        _reap(proc)
        conn.close()
        raise CandidateWorkerInfra(f"worker READY handshake failed: {exc!r}") from exc
    return proxy_class(
        proc,
        conn,
        deadline_s=deadline_s,
        device=device,
        worker_submission_path=worker_submission_path,
        worker_case_root=worker_case_root,
    )


def _peer_uid(conn: socket.socket) -> int | None:
    """The UID of the process on the other end of a connected AF_UNIX socket, via Linux SO_PEERCRED.
    Returns None if the platform does not support it (a non-Linux dev box) — callers in attestable mode
    (Linux only) treat a None as a verification failure by comparing against the expected UID."""
    import struct

    try:
        # struct ucred { pid_t pid; uid_t uid; gid_t gid; } — three native ints.
        creds = conn.getsockopt(
            socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
        )
        _pid, uid, _gid = struct.unpack("3i", creds)
        return int(uid)
    except (OSError, AttributeError, struct.error):
        return None


def _dev_env(jail_env: dict) -> dict:
    """The env for a DEV-DEGRADE worker (no nsjail, so it inherits this dict). Start from the parent env,
    apply the explicit jail_env, and SCRUB the sensitive maintainer variables that must never reach a
    candidate — the label-bearing dataset cache and any answer/lock roots. In
    attestable mode sudo already scrubs the env (only nsjail --env survives), so this matters for the
    dev/local path: it prevents a same-UID local isolation test from giving false confidence by leaving
    a label path visible."""
    env = dict(os.environ)
    # scrub sensitive maintainer vars BEFORE applying jail_env (jail_env may legitimately re-add the
    # PUBLIC checkpoint cache, but never the label-bearing dataset cache / answer roots).
    for k in (
        "KACO_DATASET_CACHE",
        "KACO_GRADING_CHECKOUT",
        "KACO_L1_MASTER_SEED",
    ):
        env.pop(k, None)
    env.update(jail_env or {})
    return env


def _reap(proc: subprocess.Popen) -> None:
    try:
        proc.kill()
        proc.wait(timeout=5)
    except Exception:
        pass


__all__ = [
    "CandidateProxy",
    "CandidateWorkerFailed",
    "CandidateWorkerInfra",
    "launch_candidate_worker",
]
