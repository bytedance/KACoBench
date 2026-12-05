# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kacobench.sandbox.candidate_ipc — versioned, no-pickle, bounded wire format for the trusted
evaluator <-> low-privilege candidate-worker channel (L3 process isolation, scoring integrity).

WHY THIS EXISTS
---------------
L3 grading runs the candidate submission in a SEPARATE low-privilege process: the maintainer-side
outer layer launches a worker as the existing `kacograder` UID (setuid down via nsjail; no new UID, no
worker-initiated sudo) and hands one socket end to the trusted evaluator (maintainer UID). A malicious
candidate construction/``forward()`` therefore cannot read the scored labels, the full eval set, the future timing
prompts, the private seeds, or the evaluator's memory. The evaluator and worker exchange messages over a
socket that the MALICIOUS worker shares, so the format is DEFENDED, not merely convenient:

  * NO pickle anywhere. Control messages are strict JSON (scalars/nested-scalars only). Tensors cross
    as safetensors byte blobs — never ``torch.load`` (a pickle-based load of a WORKER-produced blob is
    a deserialization-RCE surface, and here the worker is the hostile side). safetensors is a pure
    header+raw-buffer format with no code path on load.
  * VERSIONED. Every frame carries ``PROTOCOL_VERSION``; a mismatch is a hard error.
  * BOUNDED. Every frame is length-prefixed and refused above ``MAX_CONTROL_BYTES`` /
    ``MAX_TENSOR_BYTES`` (checked BEFORE the body is read), so a peer cannot exhaust host memory.
  * ABSOLUTE-DEADLINE armed. Every underlying read re-arms the socket timeout to the remaining
    wall-clock budget, so a peer dripping one byte under a fixed per-read timeout cannot run forever.

Timed inputs are built
worker-side to avoid per-repeat transport overhead. The
message VOCABULARY is L3-focused: import+construct once, then many timed/untimed RUN requests where the
worker times only ``solution.forward``.

This module holds NO policy about which messages are legal when — that lives in the worker entrypoint
and the evaluator proxy. It imports torch/safetensors only inside the tensor helpers so the frame layer
stays importable without torch.
"""

from __future__ import annotations

import json
import struct
from enum import Enum
from collections.abc import Mapping
from typing import Any, BinaryIO

# Bumped whenever the message set or framing changes. Evaluator and worker MUST agree exactly.
PROTOCOL_VERSION = 3

# Hard ceilings (a frame above these is a protocol violation -> the evaluator aborts the job; nothing
# is silently truncated). Control frames are scalars-only JSON, so 64 KiB is plenty. Tensor frames
# carry candidate outputs (logits [b,seq,vocab] can be large but a single timed output is bounded by
# the case shape) or generated ids or k-vectors; 256 MiB is a generous single-frame ceiling.
MAX_CONTROL_BYTES = 1 << 16  # 64 KiB per control (JSON) frame
MAX_TENSOR_BYTES = 256 << 20  # 256 MiB per tensor frame
MAX_TREE_TENSORS = 512  # bounded nested L1 input/output leaves
MAX_TREE_DEPTH = 32
MAX_TREE_TOTAL_BYTES = 512 << 20  # 512 MiB aggregate safetensors payload cap

_TAG_CONTROL = b"C"
_TAG_TENSOR = b"T"
_LEN = struct.Struct("!I")  # network-order unsigned 32-bit length prefix


class MsgType(str, Enum):
    """The L3 message vocabulary. Direction is enforced by the endpoints, not here.

    evaluator -> worker: HELLO, BUILD, RUN, CHALLENGE, SHUTDOWN.
    worker -> evaluator: READY, BUILD_OK, BUILD_ERR, RUN_RESULT, RUN_ERR, CHALLENGE_REPLY, BYE.
    """

    # evaluator -> worker
    HELLO = (
        "hello"  # handshake; body carries the sanitized meta + build-context scalars
    )
    BUILD = "build"  # import + construct submission once (tensor-dict frame may follow)
    RUN = "run"  # one forward: timed (body.timed=True) or untimed accuracy eval
    CHALLENGE = "challenge"  # leg-2 fingerprint coords for the just-returned timed output (off-clock)
    SHUTDOWN = "shutdown"  # normal teardown; worker exits cleanly

    # worker -> evaluator
    READY = "ready"  # pure harness is alive; NO submission code has run yet
    BUILD_OK = "build_ok"  # import + construction completed
    BUILD_ERR = (
        "build_err"  # import/construction raised or timed out -> candidate failure
    )
    RUN_RESULT = "run_result"  # forward done: body has elapsed_ms (timed) + shape; tensor follows
    RUN_ERR = "run_err"  # forward() raised / bad output -> candidate contract failure
    CHALLENGE_REPLY = "challenge_reply"  # candidate k-vector for the challenged coords (tensor follows)
    BYE = "bye"  # worker acknowledged shutdown and is exiting


class ProtocolError(Exception):
    """Any framing / version / bound / schema violation. Classification is PHASE-BASED: a violation
    BEFORE the worker reaches READY (launch / handshake, pure-harness) is an INFRA failure; a violation
    at ANY point AFTER READY — during BUILD/import or RUN — is a CANDIDATE failure, because the
    submission's own code is running by then and a hostile peer can deliberately emit a bad frame /
    drop the socket / exit to try to launder itself into infra. The evaluator proxy applies this rule
    (see candidate_proxy). The worker exits non-zero on any ProtocolError."""


class DeadlineExceeded(Exception):
    """A read did not complete before the ABSOLUTE deadline. Distinct from ProtocolError so the proxy
    can classify a slow/wedged worker precisely; like ProtocolError it is PHASE-BASED — a deadline
    reached before READY is infra, after READY (BUILD/import or RUN) it is a candidate failure (a
    hostile submission that hangs must not launder itself into infra)."""


# --------------------------------------------------------------------------- #
# Low-level framing: [1-byte tag][4-byte big-endian length][payload]           #
# --------------------------------------------------------------------------- #
def _read_exactly(
    stream: BinaryIO, n: int, *, deadline: Any = None, set_timeout: Any = None
) -> bytes:
    """Read exactly n bytes or raise ProtocolError on EOF (a half-closed channel = dead peer).

    ABSOLUTE-DEADLINE ENFORCEMENT (anti slow-drip): if ``deadline`` (a zero-arg callable returning
    seconds-remaining) and ``set_timeout`` (arms the socket's per-read timeout) are given, BEFORE every
    underlying read we recompute the remaining time and arm the socket to exactly that; when it hits
    zero we raise :class:`DeadlineExceeded`. Without a deadline (tests over BytesIO), behavior is
    unchanged."""
    import socket as _socket

    buf = bytearray()
    while len(buf) < n:
        if deadline is not None:
            rem = deadline()
            if rem <= 0:
                raise DeadlineExceeded(f"deadline exceeded after {len(buf)}/{n} bytes")
            if set_timeout is not None:
                set_timeout(rem)
        try:
            chunk = stream.read(n - len(buf))
        except _socket.timeout as exc:
            raise DeadlineExceeded(
                f"read timed out after {len(buf)}/{n} bytes"
            ) from exc
        if not chunk:
            raise ProtocolError(
                f"channel closed after {len(buf)}/{n} bytes (peer died?)"
            )
        buf.extend(chunk)
    return bytes(buf)


def _write_all(stream: BinaryIO, data: bytes) -> None:
    """Write ALL of data, tolerating short writes; raise if the stream makes no progress (broken)."""
    view = memoryview(data)
    total = 0
    while total < len(view):
        n = stream.write(view[total:])
        if not n:
            raise ProtocolError(
                "stream.write made no progress (broken / non-blocking channel)"
            )
        total += n


def _write_frame(stream: BinaryIO, tag: bytes, payload: bytes) -> None:
    _write_all(stream, tag)
    _write_all(stream, _LEN.pack(len(payload)))
    _write_all(stream, payload)
    stream.flush()


def send_control(
    stream: BinaryIO, msg_type: MsgType, body: dict[str, Any] | None = None
) -> None:
    """Send a JSON control frame {version, type, body}. ``body`` must be None or a dict. Scalars only;
    ``allow_nan=False`` rejects NaN/Infinity (not valid JSON)."""
    if body is not None and not isinstance(body, dict):
        raise ProtocolError(
            f"control body must be a dict or None, got {type(body).__name__}"
        )
    frame = {
        "version": PROTOCOL_VERSION,
        "type": MsgType(msg_type).value,
        "body": body or {},
    }
    try:
        payload = json.dumps(frame, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    except ValueError as exc:
        raise ProtocolError(
            f"control body not strict-JSON serializable: {exc}"
        ) from exc
    if len(payload) > MAX_CONTROL_BYTES:
        raise ProtocolError(
            f"control frame {len(payload)}B exceeds cap {MAX_CONTROL_BYTES}B"
        )
    _write_frame(stream, _TAG_CONTROL, payload)


def recv_control(
    stream: BinaryIO, *, deadline: Any = None, set_timeout: Any = None
) -> tuple[MsgType, dict[str, Any]]:
    """Read one control frame; validate tag, length bound, and the STRICT schema: a JSON object with
    EXACTLY keys {version, type, body}, integer version == PROTOCOL_VERSION, a known type, dict body.
    Any deviation is a ProtocolError. NaN/Infinity tokens are rejected on the RECEIVE side too (a
    hostile worker can write the fd directly, bypassing send_control's allow_nan)."""
    tag = _read_exactly(stream, 1, deadline=deadline, set_timeout=set_timeout)
    if tag != _TAG_CONTROL:
        raise ProtocolError(f"expected control frame, got tag {tag!r}")
    (length,) = _LEN.unpack(
        _read_exactly(stream, _LEN.size, deadline=deadline, set_timeout=set_timeout)
    )
    if length > MAX_CONTROL_BYTES:
        raise ProtocolError(
            f"control frame length {length}B exceeds cap {MAX_CONTROL_BYTES}B"
        )
    raw = _read_exactly(stream, length, deadline=deadline, set_timeout=set_timeout)
    try:
        frame = json.loads(
            raw.decode("utf-8"),
            parse_constant=lambda c: (_ for _ in ()).throw(
                ProtocolError(f"illegal JSON constant {c!r}")
            ),
        )
    except ProtocolError:
        raise
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
        RecursionError,
    ) as exc:
        raise ProtocolError(f"control frame not valid JSON: {exc!r}") from exc
    if not isinstance(frame, dict):
        raise ProtocolError(
            f"control frame is not a JSON object: {type(frame).__name__}"
        )
    if set(frame.keys()) != {"version", "type", "body"}:
        raise ProtocolError(f"control frame has unexpected keys {sorted(frame.keys())}")
    version = frame["version"]
    if not isinstance(version, int) or isinstance(version, bool):
        raise ProtocolError(f"version must be an int, got {type(version).__name__}")
    if version != PROTOCOL_VERSION:
        raise ProtocolError(f"version mismatch: got {version}, want {PROTOCOL_VERSION}")
    body = frame["body"]
    if not isinstance(body, dict):
        raise ProtocolError(
            f"control frame body must be an object, got {type(body).__name__}"
        )
    try:
        return MsgType(frame["type"]), body
    except (KeyError, ValueError) as exc:
        raise ProtocolError(f"unknown message type: {frame.get('type')!r}") from exc


# --------------------------------------------------------------------------- #
# Tensor frames: safetensors bytes (NEVER pickle / torch.load).                #
# --------------------------------------------------------------------------- #
_TENSOR_KEY = "t"


def send_tensor(stream: BinaryIO, tensor: Any) -> None:
    """Serialize ONE torch tensor to a safetensors blob and send it (length-bounded). Moved to CPU +
    contiguous first. Refuses a blob above MAX_TENSOR_BYTES."""
    import torch
    from safetensors.torch import save as st_save

    if not isinstance(tensor, torch.Tensor):
        raise ProtocolError(
            f"send_tensor expects a torch.Tensor, got {type(tensor).__name__}"
        )
    payload = st_save({_TENSOR_KEY: tensor.detach().to("cpu").contiguous()})
    if len(payload) > MAX_TENSOR_BYTES:
        raise ProtocolError(
            f"tensor frame {len(payload)}B exceeds cap {MAX_TENSOR_BYTES}B"
        )
    _write_frame(stream, _TAG_TENSOR, payload)


def recv_tensor(
    stream: BinaryIO,
    *,
    deadline: Any = None,
    set_timeout: Any = None,
    payload_budget: list[int] | None = None,
    allow_run_error: bool = False,
) -> Any:
    """Read one tensor frame; validate tag + byte bound (BEFORE reading the body), then load the
    safetensors blob (no pickle/code path). A corrupt/hostile blob -> ProtocolError."""
    from safetensors.torch import load as st_load

    tag = _read_exactly(stream, 1, deadline=deadline, set_timeout=set_timeout)
    if allow_run_error and tag == _TAG_CONTROL:
        import io

        header = _read_exactly(
            stream, _LEN.size, deadline=deadline, set_timeout=set_timeout
        )
        (length,) = _LEN.unpack(header)
        if length > MAX_CONTROL_BYTES:
            raise ProtocolError(
                f"control frame length {length}B exceeds cap {MAX_CONTROL_BYTES}B"
            )
        payload = _read_exactly(
            stream, length, deadline=deadline, set_timeout=set_timeout
        )
        kind, body = recv_control(io.BytesIO(tag + header + payload))
        if kind == MsgType.RUN_ERR:
            raise ProtocolError(f"worker result transfer failed: {body.get('error')}")
        raise ProtocolError(f"expected tensor or RUN_ERR, got {kind}")
    if tag != _TAG_TENSOR:
        raise ProtocolError(f"expected tensor frame, got tag {tag!r}")
    (length,) = _LEN.unpack(
        _read_exactly(stream, _LEN.size, deadline=deadline, set_timeout=set_timeout)
    )
    if length > MAX_TENSOR_BYTES:
        raise ProtocolError(
            f"tensor frame length {length}B exceeds cap {MAX_TENSOR_BYTES}B"
        )
    if payload_budget is not None:
        if (
            type(payload_budget) is not list
            or len(payload_budget) != 1
            or type(payload_budget[0]) is not int
        ):
            raise ProtocolError("tensor payload budget must be one mutable integer")
        if length > payload_budget[0]:
            raise ProtocolError(
                f"tensor frame length {length}B exceeds remaining tree budget {payload_budget[0]}B"
            )
        payload_budget[0] -= length
    payload = _read_exactly(stream, length, deadline=deadline, set_timeout=set_timeout)
    try:
        loaded = st_load(payload)
    except Exception as exc:
        raise ProtocolError(f"tensor frame not valid safetensors: {exc!r}") from exc
    if list(loaded.keys()) != [_TENSOR_KEY]:
        raise ProtocolError(
            f"tensor frame carried unexpected keys {list(loaded.keys())}"
        )
    return loaded[_TENSOR_KEY]


def send_tensor_dict(stream: BinaryIO, tensors: dict) -> None:
    """Serialize a dict of {str: torch.Tensor} to ONE safetensors blob and send it (length-bounded).
    This is how an unlabeled input batch (a dict of tensors) crosses. Non-tensor scalars ride the
    preceding control frame's JSON body, never here."""
    import torch
    from safetensors.torch import save as st_save

    if not isinstance(tensors, dict) or not tensors:
        raise ProtocolError("send_tensor_dict expects a non-empty dict of tensors")
    out = {}
    for key, val in tensors.items():
        if not isinstance(key, str) or not key:
            raise ProtocolError(f"tensor-dict key must be a non-empty str, got {key!r}")
        if not isinstance(val, torch.Tensor):
            raise ProtocolError(
                f"tensor-dict value for {key!r} must be a Tensor, got {type(val).__name__}"
            )
        out[key] = val.detach().to("cpu").contiguous()
    payload = st_save(out)
    if len(payload) > MAX_TENSOR_BYTES:
        raise ProtocolError(
            f"tensor-dict frame {len(payload)}B exceeds cap {MAX_TENSOR_BYTES}B"
        )
    _write_frame(stream, _TAG_TENSOR, payload)


def send_tensor_dict_frames(stream: BinaryIO, tensors: dict, keys: list[str]) -> None:
    """Send a large public tensor dictionary as individually bounded frames."""
    if (
        type(tensors) is not dict
        or type(keys) is not list
        or not keys
        or keys != sorted(tensors)
        or len(keys) != len(set(keys))
        or any(type(key) is not str or not key for key in keys)
    ):
        raise ProtocolError(
            "chunked tensor-dict keys differ from the exact sorted dictionary keys"
        )
    for key in keys:
        send_tensor(stream, tensors[key])


def recv_tensor_dict(
    stream: BinaryIO, *, deadline: Any = None, set_timeout: Any = None
) -> dict:
    """Read one tensor-dict frame (safetensors, no pickle) with the same tag + byte-bound checks as
    :func:`recv_tensor`. Returns {str: torch.Tensor}."""
    from safetensors.torch import load as st_load

    tag = _read_exactly(stream, 1, deadline=deadline, set_timeout=set_timeout)
    if tag != _TAG_TENSOR:
        raise ProtocolError(f"expected tensor frame, got tag {tag!r}")
    (length,) = _LEN.unpack(
        _read_exactly(stream, _LEN.size, deadline=deadline, set_timeout=set_timeout)
    )
    if length > MAX_TENSOR_BYTES:
        raise ProtocolError(
            f"tensor-dict frame length {length}B exceeds cap {MAX_TENSOR_BYTES}B"
        )
    payload = _read_exactly(stream, length, deadline=deadline, set_timeout=set_timeout)
    try:
        return dict(st_load(payload))
    except Exception as exc:
        raise ProtocolError(
            f"tensor-dict frame not valid safetensors: {exc!r}"
        ) from exc


def recv_tensor_dict_frames(
    stream: BinaryIO,
    keys: list[str],
    *,
    deadline: Any = None,
    set_timeout: Any = None,
    allow_run_error: bool = False,
) -> dict:
    """Receive the exact individually bounded members announced in control JSON."""
    if (
        type(keys) is not list
        or not keys
        or keys != sorted(keys)
        or len(keys) != len(set(keys))
        or any(type(key) is not str or not key for key in keys)
    ):
        raise ProtocolError("chunked tensor-dict control keys are invalid")
    return {
        key: recv_tensor(
            stream,
            deadline=deadline,
            set_timeout=set_timeout,
            allow_run_error=allow_run_error,
        )
        for key in keys
    }


def send_numpy_tensor(stream: BinaryIO, tensor: Any) -> None:
    """Send one dense NumPy tensor through the no-pickle safetensors frame.

    This is the JAX-native counterpart of :func:`send_tensor`.  It exists for
    R1 so the candidate worker can return an action carrier without importing
    Torch or sharing evaluator memory.
    """
    import numpy as np
    from safetensors.numpy import save as st_save

    if type(tensor) is not np.ndarray or tensor.dtype.hasobject:
        raise ProtocolError("send_numpy_tensor expects a dense non-object ndarray")
    payload = st_save({_TENSOR_KEY: np.ascontiguousarray(tensor)})
    if len(payload) > MAX_TENSOR_BYTES:
        raise ProtocolError(
            f"NumPy tensor frame {len(payload)}B exceeds cap {MAX_TENSOR_BYTES}B"
        )
    _write_frame(stream, _TAG_TENSOR, payload)


def recv_numpy_tensor(
    stream: BinaryIO, *, deadline: Any = None, set_timeout: Any = None
) -> Any:
    """Receive one dense NumPy tensor from a bounded safetensors frame."""
    import numpy as np
    from safetensors.numpy import load as st_load

    tag = _read_exactly(stream, 1, deadline=deadline, set_timeout=set_timeout)
    if tag != _TAG_TENSOR:
        raise ProtocolError(f"expected NumPy tensor frame, got tag {tag!r}")
    (length,) = _LEN.unpack(
        _read_exactly(stream, _LEN.size, deadline=deadline, set_timeout=set_timeout)
    )
    if length > MAX_TENSOR_BYTES:
        raise ProtocolError(
            f"NumPy tensor frame length {length}B exceeds cap {MAX_TENSOR_BYTES}B"
        )
    payload = _read_exactly(stream, length, deadline=deadline, set_timeout=set_timeout)
    try:
        loaded = st_load(payload)
    except Exception as exc:
        raise ProtocolError(
            f"NumPy tensor frame not valid safetensors: {exc!r}"
        ) from exc
    if list(loaded) != [_TENSOR_KEY]:
        raise ProtocolError(
            f"NumPy tensor frame carried unexpected keys {list(loaded)}"
        )
    value = loaded[_TENSOR_KEY]
    if type(value) is not np.ndarray or value.dtype.hasobject:
        raise ProtocolError("NumPy tensor frame decoded to a non-dense array")
    return np.ascontiguousarray(value)


def send_numpy_tensor_dict(stream: BinaryIO, tensors: dict[str, Any]) -> None:
    """Send a public NumPy tensor dictionary as one bounded safetensors frame."""
    import numpy as np
    from safetensors.numpy import save as st_save

    if type(tensors) is not dict or not tensors:
        raise ProtocolError("send_numpy_tensor_dict expects a non-empty exact dict")
    out = {}
    for key, value in tensors.items():
        if type(key) is not str or not key:
            raise ProtocolError(f"NumPy tensor-dict key is invalid: {key!r}")
        if type(value) is not np.ndarray or value.dtype.hasobject:
            raise ProtocolError(
                f"NumPy tensor-dict member {key!r} is not a dense ndarray"
            )
        out[key] = np.ascontiguousarray(value)
    payload = st_save(out)
    if len(payload) > MAX_TENSOR_BYTES:
        raise ProtocolError(
            f"NumPy tensor-dict frame {len(payload)}B exceeds cap {MAX_TENSOR_BYTES}B"
        )
    _write_frame(stream, _TAG_TENSOR, payload)


def recv_numpy_tensor_dict(
    stream: BinaryIO, *, deadline: Any = None, set_timeout: Any = None
) -> dict[str, Any]:
    """Receive a public NumPy tensor dictionary without pickle or Torch."""
    import numpy as np
    from safetensors.numpy import load as st_load

    tag = _read_exactly(stream, 1, deadline=deadline, set_timeout=set_timeout)
    if tag != _TAG_TENSOR:
        raise ProtocolError(f"expected NumPy tensor-dict frame, got tag {tag!r}")
    (length,) = _LEN.unpack(
        _read_exactly(stream, _LEN.size, deadline=deadline, set_timeout=set_timeout)
    )
    if length > MAX_TENSOR_BYTES:
        raise ProtocolError(
            f"NumPy tensor-dict frame length {length}B exceeds cap {MAX_TENSOR_BYTES}B"
        )
    payload = _read_exactly(stream, length, deadline=deadline, set_timeout=set_timeout)
    try:
        loaded = dict(st_load(payload))
    except Exception as exc:
        raise ProtocolError(
            f"NumPy tensor-dict frame not valid safetensors: {exc!r}"
        ) from exc
    if not loaded or any(
        type(key) is not str
        or not key
        or type(value) is not np.ndarray
        or value.dtype.hasobject
        for key, value in loaded.items()
    ):
        raise ProtocolError("NumPy tensor-dict decoded to an invalid member universe")
    return {key: np.ascontiguousarray(value) for key, value in loaded.items()}


def pack_tensor_tree(value: Any) -> tuple[dict[str, Any], list[Any]]:
    """Describe a nested public tensor tree and collect its tensor leaves.

    The descriptor is strict JSON and tensors remain in bounded safetensors
    frames.  This deliberately supports only the answer-free L1 surface:
    tensors, string-keyed mappings, tuples/lists, and JSON scalars.  Pickle and
    arbitrary Python objects never cross the candidate boundary.
    """

    import math
    import torch

    tensors: list[Any] = []

    def visit(node: Any, depth: int) -> dict[str, Any]:
        if depth > MAX_TREE_DEPTH:
            raise ProtocolError(f"tensor tree exceeds depth cap {MAX_TREE_DEPTH}")
        if isinstance(node, torch.Tensor):
            tensors.append(node)
            if len(tensors) > MAX_TREE_TENSORS:
                raise ProtocolError(f"tensor tree exceeds leaf cap {MAX_TREE_TENSORS}")
            return {
                "kind": "tensor",
                "shape": [int(dim) for dim in node.shape],
                "dtype": str(node.dtype).removeprefix("torch."),
                "nbytes": int(node.numel() * node.element_size()),
            }
        if node is None or type(node) in (bool, int, str):
            return {"kind": "scalar", "value": node}
        if type(node) is float:
            if not math.isfinite(node):
                raise ProtocolError("tensor-tree scalar floats must be finite")
            return {"kind": "scalar", "value": node}
        if isinstance(node, Mapping):
            items: list[list[Any]] = []
            for key, nested in node.items():
                if type(key) is not str or not key:
                    raise ProtocolError(
                        "tensor-tree mapping keys must be non-empty strings"
                    )
                items.append([key, visit(nested, depth + 1)])
            return {"kind": "mapping", "items": items}
        if isinstance(node, tuple):
            return {
                "kind": "tuple",
                "items": [visit(nested, depth + 1) for nested in node],
            }
        if isinstance(node, list):
            return {
                "kind": "list",
                "items": [visit(nested, depth + 1) for nested in node],
            }
        raise ProtocolError(f"unsupported tensor-tree value {type(node).__name__}")

    return visit(value, 0), tensors


def send_tensor_tree_frames(stream: BinaryIO, tensors: list[Any]) -> None:
    """Send tensor leaves previously returned by :func:`pack_tensor_tree`."""

    if type(tensors) is not list or len(tensors) > MAX_TREE_TENSORS:
        raise ProtocolError("invalid tensor-tree frame list")
    for tensor in tensors:
        send_tensor(stream, tensor)


def recv_tensor_tree(
    stream: BinaryIO,
    descriptor: Any,
    *,
    deadline: Any = None,
    set_timeout: Any = None,
    max_total_bytes: int = MAX_TREE_TOTAL_BYTES,
) -> Any:
    """Validate the entire descriptor first, then receive bounded tensor leaves."""

    validate_tensor_tree_descriptor(descriptor)
    if (
        type(max_total_bytes) is not int
        or not 0 < max_total_bytes <= MAX_TREE_TOTAL_BYTES
    ):
        raise ProtocolError(f"invalid tensor-tree total byte cap {max_total_bytes!r}")
    payload_budget = [max_total_bytes]
    tensor_count = 0

    def visit(node: Any, depth: int) -> Any:
        nonlocal tensor_count
        if depth > MAX_TREE_DEPTH:
            raise ProtocolError(f"tensor tree exceeds depth cap {MAX_TREE_DEPTH}")
        if type(node) is not dict or type(node.get("kind")) is not str:
            raise ProtocolError("tensor-tree descriptor node must be a typed object")
        kind = node["kind"]
        if kind == "tensor":
            tensor_count += 1
            if tensor_count > MAX_TREE_TENSORS:
                raise ProtocolError(f"tensor tree exceeds leaf cap {MAX_TREE_TENSORS}")
            tensor = recv_tensor(
                stream,
                deadline=deadline,
                set_timeout=set_timeout,
                payload_budget=payload_budget,
            )
            actual_shape = [int(dim) for dim in tensor.shape]
            actual_dtype = str(tensor.dtype).removeprefix("torch.")
            actual_nbytes = int(tensor.numel() * tensor.element_size())
            if (
                actual_shape != node["shape"]
                or actual_dtype != node["dtype"]
                or actual_nbytes != node["nbytes"]
            ):
                raise ProtocolError(
                    "tensor frame disagrees with its prevalidated descriptor"
                )
            return tensor
        if kind == "scalar":
            if set(node) != {"kind", "value"}:
                raise ProtocolError("scalar descriptor has unexpected fields")
            value = node["value"]
            if value is not None and type(value) not in (bool, int, float, str):
                raise ProtocolError("tensor-tree scalar is not strict JSON")
            return value
        if kind in {"mapping", "tuple", "list"}:
            if set(node) != {"kind", "items"} or type(node["items"]) is not list:
                raise ProtocolError(f"{kind} descriptor has invalid items")
            if kind == "mapping":
                result: dict[str, Any] = {}
                for item in node["items"]:
                    if (
                        type(item) is not list
                        or len(item) != 2
                        or type(item[0]) is not str
                        or not item[0]
                    ):
                        raise ProtocolError("mapping descriptor item is invalid")
                    if item[0] in result:
                        raise ProtocolError(f"duplicate mapping key {item[0]!r}")
                    result[item[0]] = visit(item[1], depth + 1)
                return result
            values = [visit(item, depth + 1) for item in node["items"]]
            return tuple(values) if kind == "tuple" else values
        raise ProtocolError(f"unknown tensor-tree descriptor kind {kind!r}")

    return visit(descriptor, 0)


def validate_tensor_tree_descriptor(descriptor: Any) -> dict[str, int]:
    """Validate a complete descriptor without reading any tensor frame."""

    tensor_count = 0
    declared_nbytes = 0

    def visit(node: Any, depth: int) -> None:
        nonlocal tensor_count, declared_nbytes
        if depth > MAX_TREE_DEPTH:
            raise ProtocolError(f"tensor tree exceeds depth cap {MAX_TREE_DEPTH}")
        if type(node) is not dict or type(node.get("kind")) is not str:
            raise ProtocolError("tensor-tree descriptor node must be a typed object")
        kind = node["kind"]
        if kind == "tensor":
            if set(node) != {"kind", "shape", "dtype", "nbytes"}:
                raise ProtocolError("tensor descriptor has unexpected fields")
            shape, dtype, nbytes = node["shape"], node["dtype"], node["nbytes"]
            if (
                type(shape) is not list
                or any(type(dim) is not int or dim < 0 for dim in shape)
                or type(dtype) is not str
                or not dtype
                or type(nbytes) is not int
                or nbytes < 0
            ):
                raise ProtocolError("tensor descriptor metadata is invalid")
            tensor_count += 1
            declared_nbytes += nbytes
            if tensor_count > MAX_TREE_TENSORS:
                raise ProtocolError(f"tensor tree exceeds leaf cap {MAX_TREE_TENSORS}")
            return
        if kind == "scalar":
            if set(node) != {"kind", "value"}:
                raise ProtocolError("scalar descriptor has unexpected fields")
            value = node["value"]
            if value is not None and type(value) not in (bool, int, float, str):
                raise ProtocolError("tensor-tree scalar is not strict JSON")
            return
        if kind not in {"mapping", "tuple", "list"}:
            raise ProtocolError(f"unknown tensor-tree descriptor kind {kind!r}")
        if set(node) != {"kind", "items"} or type(node["items"]) is not list:
            raise ProtocolError(f"{kind} descriptor has invalid items")
        if kind == "mapping":
            seen: set[str] = set()
            for item in node["items"]:
                if (
                    type(item) is not list
                    or len(item) != 2
                    or type(item[0]) is not str
                    or not item[0]
                ):
                    raise ProtocolError("mapping descriptor item is invalid")
                if item[0] in seen:
                    raise ProtocolError(f"duplicate mapping key {item[0]!r}")
                seen.add(item[0])
                visit(item[1], depth + 1)
        else:
            for item in node["items"]:
                visit(item, depth + 1)

    visit(descriptor, 0)
    return {"tensor_count": tensor_count, "declared_nbytes": declared_nbytes}


def validate_output_tree_descriptor(descriptor: Any, reference: Any) -> int:
    """Match an untrusted output descriptor to the private reference before body reads.

    Returns the strict aggregate wire-payload budget for the subsequent receive.
    Candidate tensors may use FP16/BF16/FP32/FP64, but container structure,
    mapping keys, leaf count, and every shape must exactly match the reference.
    """

    import torch

    validate_tensor_tree_descriptor(descriptor)
    allowed_sizes = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}
    leaves = 0
    max_raw_bytes = 0

    def mapping_items(node: dict[str, Any]) -> dict[str, Any]:
        return {item[0]: item[1] for item in node["items"]}

    def visit(node: Any, expected: Any) -> None:
        nonlocal leaves, max_raw_bytes
        kind = node["kind"]
        if isinstance(expected, torch.Tensor):
            if kind != "tensor":
                raise ProtocolError(
                    "candidate output tree differs from reference tensor structure"
                )
            shape = [int(dim) for dim in expected.shape]
            if node["shape"] != shape or node["dtype"] not in allowed_sizes:
                raise ProtocolError(
                    "candidate output tensor shape/dtype is not allowed by reference"
                )
            numel = int(expected.numel())
            if node["nbytes"] != numel * allowed_sizes[node["dtype"]]:
                raise ProtocolError(
                    "candidate output tensor nbytes disagrees with shape/dtype"
                )
            leaves += 1
            max_raw_bytes += numel * 8
            return
        if isinstance(expected, Mapping):
            if kind != "mapping":
                raise ProtocolError("candidate output mapping structure mismatch")
            actual = mapping_items(node)
            if set(actual) != {str(key) for key in expected}:
                raise ProtocolError("candidate output mapping keys mismatch")
            for key, nested in expected.items():
                visit(actual[str(key)], nested)
            return
        if isinstance(expected, (tuple, list)):
            if kind not in {"tuple", "list"} or len(node["items"]) != len(expected):
                raise ProtocolError("candidate output sequence structure mismatch")
            for actual, nested in zip(node["items"], expected):
                visit(actual, nested)
            return
        raise ProtocolError(
            f"unsupported private reference leaf {type(expected).__name__}"
        )

    visit(descriptor, reference)
    # safetensors adds a small header per leaf.  The raw-data term uses the
    # largest allowed element size, independent of the candidate's claim.
    budget = max_raw_bytes + leaves * 4096
    if budget <= 0 or budget > MAX_TREE_TOTAL_BYTES:
        raise ProtocolError(
            f"reference-derived output budget {budget}B exceeds global cap"
        )
    return budget


__all__ = [
    "PROTOCOL_VERSION",
    "MAX_CONTROL_BYTES",
    "MAX_TENSOR_BYTES",
    "MAX_TREE_TENSORS",
    "MAX_TREE_DEPTH",
    "MAX_TREE_TOTAL_BYTES",
    "MsgType",
    "ProtocolError",
    "DeadlineExceeded",
    "send_control",
    "recv_control",
    "send_tensor",
    "recv_tensor",
    "send_tensor_dict",
    "recv_tensor_dict",
    "send_tensor_dict_frames",
    "recv_tensor_dict_frames",
    "send_numpy_tensor",
    "recv_numpy_tensor",
    "send_numpy_tensor_dict",
    "recv_numpy_tensor_dict",
    "pack_tensor_tree",
    "send_tensor_tree_frames",
    "recv_tensor_tree",
    "validate_tensor_tree_descriptor",
    "validate_output_tree_descriptor",
]
