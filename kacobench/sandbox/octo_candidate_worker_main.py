# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Low-privilege JAX worker for the R1 Octo action carrier.

The worker receives only the tensor panel plus evaluator-selected per-call seeds
and the public model/source identity.  It loads and runs Octo in its own process and sends
quality actions over the no-pickle IPC; timed outputs are not retained.
Scoring state is never an argument, control field, environment variable, or
filesystem path in this process.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np

from kacobench.evaluation.l3.octo_action_fidelity import (
    ACTION_DIMENSION,
    ACTION_HORIZON,
    PublicActionPanel,
    SEED_COUNT,
    model_inputs,
    public_row,
    run_action_panel,
)
from kacobench.sandbox import candidate_ipc as P
from kacobench.timing import timing_for_level


FAMILY = "octo_action_fidelity_external"
CHECKPOINT_REVISION = "39d6c88fdbbcf6f841481a7d732f68c612d04609"


def _socket_stream(fd: int):
    import socket

    sock = socket.socket(fileno=fd)
    sock.setblocking(True)
    return sock, sock.makefile("rwb", buffering=0)


def _socket_stream_connect(sock_path: str):
    import socket

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.setblocking(True)
    sock.connect(sock_path)
    return sock, sock.makefile("rwb", buffering=0)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    channel = parser.add_mutually_exclusive_group(required=True)
    channel.add_argument("--fd", type=int)
    channel.add_argument("--sock-path")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--deadline-s", type=float, default=0.0)
    return parser.parse_args()


def _deadline_helpers(sock: Any, deadline_s: float):
    if deadline_s <= 0:
        return {}
    started = time.monotonic()

    def remaining() -> float:
        return deadline_s - (time.monotonic() - started)

    def set_timeout(seconds: float) -> None:
        sock.settimeout(max(0.001, float(seconds)))

    return {"deadline": remaining, "set_timeout": set_timeout}


def _load_model(checkpoint_dir: Path, candidate_source: Path):
    if str(candidate_source) not in sys.path:
        sys.path.insert(0, str(candidate_source))
    from octo.model.octo_model import OctoModel

    return OctoModel.load_pretrained(str(checkpoint_dir))


def _forward_function(model: Any):
    import jax

    def forward(observation: Any, task: Any, seed: int) -> np.ndarray:
        output = model.sample_actions(
            observation,
            task,
            argmax=False,
            rng=jax.random.PRNGKey(seed),
        )
        output.block_until_ready()
        value = np.asarray(output)
        if value.shape != (1, ACTION_HORIZON, ACTION_DIMENSION):
            raise RuntimeError(f"Octo returned unexpected action shape {value.shape}")
        if value.dtype != np.float32 or not np.isfinite(value).all():
            raise RuntimeError("Octo action output is not finite float32")
        return np.ascontiguousarray(value[0])

    return forward


def _candidate_forward_function(solution: Any, model: Any):
    """Adapt the standard KacoSolution.forward contract to one Octo policy call."""

    def forward(observation: Any, task: Any, seed: int) -> np.ndarray:
        output = solution.forward(
            {
                "module": model,
                "observation": observation,
                "task": task,
                "seed": int(seed),
                "argmax": False,
            }
        )
        if hasattr(output, "block_until_ready"):
            output.block_until_ready()
        value = np.asarray(output)
        if value.shape == (1, ACTION_HORIZON, ACTION_DIMENSION):
            value = value[0]
        if value.shape != (ACTION_HORIZON, ACTION_DIMENSION):
            raise RuntimeError(
                f"Octo candidate returned unexpected action shape {value.shape}"
            )
        if value.dtype != np.float32 or not np.isfinite(value).all():
            raise RuntimeError("Octo candidate action output is not finite float32")
        return np.ascontiguousarray(value)

    return forward


def _warm_up(forward: Any, panel: Any, measured_seeds: np.ndarray, count: int) -> float:
    observation, task = model_inputs(public_row(panel, 0))
    observation["image_primary"] = observation["image_primary"].copy()
    observation["image_primary"][0, 0, 0, 0, 0] ^= np.uint8(1)
    observation["proprio"] = observation["proprio"].copy()
    observation["proprio"][0, 0, 0] += np.float32(0.125)
    task["language_instruction"] = {
        key: value.copy() for key, value in task["language_instruction"].items()
    }
    token_ids = task["language_instruction"]["input_ids"]
    token_ids[0, 0] = np.int32((int(token_ids[0, 0]) + 1) % 32128)
    occupied = set(map(int, measured_seeds.reshape(-1).tolist()))
    warmup_seed = 0
    while warmup_seed in occupied:
        warmup_seed += 1
    elapsed = 0.0
    first = None
    for _ in range(count):
        started = time.perf_counter()
        output = forward(observation, task, warmup_seed)
        elapsed += time.perf_counter() - started
        if first is None:
            first = output.copy()
        elif not np.array_equal(first, output):
            raise RuntimeError("fixed-key Octo inference is not bitwise deterministic")
    return elapsed


def _memory_snapshot(device: Any) -> dict[str, int]:
    try:
        return {key: int(value) for key, value in (device.memory_stats() or {}).items()}
    except Exception:
        return {}


def _time_self_check_input(forward, panel, seed, counts) -> tuple[float, float]:
    """Warm up and time one public observation; quality uses the full panel separately."""

    n_warmup, n_repeat = counts
    warmup_seconds = 0.0
    samples = []
    first = None
    for index in range(n_warmup + n_repeat):
        observation, task = model_inputs(public_row(panel, 0))
        started = time.perf_counter()
        output = forward(observation, task, seed)  # adapters synchronize JAX outputs
        elapsed = time.perf_counter() - started
        if index < n_warmup:
            warmup_seconds += elapsed
            if first is None:
                first = output.copy()
            elif not np.array_equal(first, output):
                raise RuntimeError(
                    "fixed-key Octo inference is not bitwise deterministic"
                )
        else:
            samples.append(elapsed)
    return warmup_seconds, float(np.median(samples))


def _run_formal_panel(forward, panel, seeds):
    """Time sampled calls, then independently infer the complete quality panel."""

    counts = timing_for_level("l3")
    warmup_seconds = _warm_up(forward, panel, seeds, counts["n_warmup"])
    samples = []
    # Spread timing across the panel, using each evaluator-selected key only once.
    for flat_index in np.linspace(0, seeds.size - 1, counts["n_repeat"], dtype=int):
        row, seed_index = divmod(int(flat_index), SEED_COUNT)
        observation, task = model_inputs(public_row(panel, row))
        seed = int(seeds[row, seed_index])
        started = time.perf_counter()
        forward(observation, task, seed)
        samples.append(time.perf_counter() - started)

    actions = run_action_panel(panel, seeds, forward)
    return actions, warmup_seconds, float(np.median(samples))


def _build(body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    # BUILD fields are written by the trusted evaluator (octo_action_fidelity_external).
    checkpoint_dir = Path(body["checkpoint_dir"])
    candidate_source = Path(body["candidate_source"])
    hf_cache = Path(body["hf_cache"])
    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["TRANSFORMERS_CACHE"] = str(hf_cache / "hub")

    started = time.perf_counter()
    model = _load_model(checkpoint_dir, candidate_source)
    load_seconds = time.perf_counter() - started

    import jax

    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        raise RuntimeError(
            f"R1 candidate requires exactly one JAX GPU, found {devices}"
        )
    leaves = jax.tree_util.tree_leaves(model.params)
    parameter_count = sum(int(np.prod(value.shape)) for value in leaves)
    state: dict[str, Any] = {
        "model": model,
        "solution": None,
    }
    submission_path = body.get("submission_path")
    if submission_path is not None:
        from kacobench.evaluation.grade_common import (
            CandidatePrepBudget,
            _load_submission,
        )

        budget = CandidatePrepBudget(body.get("prep_timeout_s"))
        with budget.guard("submission import"):
            solution_class = _load_submission(Path(submission_path))
        public_meta = body.get("meta") or {}
        case_input = {
            "module": model,
            "phase": "policy_action_chunk",
            "argmax": False,
            "action_horizon": ACTION_HORIZON,
            "action_dimension": ACTION_DIMENSION,
        }
        with budget.guard("__init__()"):
            solution = solution_class({"meta": public_meta, "case_input": case_input})
        if not isinstance(getattr(solution, "solution_id", None), str) or not callable(
            getattr(solution, "forward", None)
        ):
            raise TypeError("Octo submission must expose solution_id and forward")
        state["solution"] = solution
        state["prep_budget"] = budget
    return state, {
        "model_load_seconds": load_seconds,
        "jax_devices": [str(device) for device in devices],
        "parameter_leaves": len(leaves),
        "parameter_count": parameter_count,
    }


def _run(
    state: dict[str, Any], body: dict[str, Any], stream: Any, dl: dict[str, Any]
) -> None:
    # RUN fields, the public panel and the seed panel are built and validated by the trusted
    # evaluator (octo_action_fidelity.load_public_panel); they are not re-checked here.
    expected_count = body["expected_count"]
    self_check_timing = body["self_check_timing"]
    tensors = P.recv_numpy_tensor_dict(stream, **dl)
    seeds = P.recv_numpy_tensor(stream, **dl)
    panel = PublicActionPanel(dict(tensors))
    forward = (
        _forward_function(state["model"])
        if state["solution"] is None
        else _candidate_forward_function(state["solution"], state["model"])
    )
    budget = state.get("prep_budget")
    if budget is not None:
        # The preparation budget covers the candidate's first execution too (JAX compiles on the
        # first call), as for every other level; later calls are not bounded by it.
        candidate_forward, first_call = forward, [True]

        def forward(*args):
            if first_call[0]:
                first_call[0] = False
                with budget.guard("first forward() (includes JAX compilation)"):
                    return candidate_forward(*args)
            return candidate_forward(*args)

    if self_check_timing is not None:
        warmup_seconds, inference_seconds = _time_self_check_input(
            forward,
            panel,
            int(seeds[0, 0]),
            self_check_timing,
        )
        actions = run_action_panel(panel, seeds, forward)
    else:
        actions, warmup_seconds, inference_seconds = _run_formal_panel(
            forward,
            panel,
            seeds,
        )

    import jax

    device = jax.devices()[0]
    P.send_control(
        stream,
        P.MsgType.RUN_RESULT,
        {
            "inference_seconds": inference_seconds,
            "jit_warmup_seconds": warmup_seconds,
            "inference_calls": expected_count * SEED_COUNT,
            "timing_calls": (
                self_check_timing[1]
                if self_check_timing is not None
                else timing_for_level("l3")["n_repeat"]
            ),
            "memory_stats": _memory_snapshot(device),
        },
    )
    P.send_numpy_tensor(stream, actions)


def main() -> int:
    args = _parse_args()
    if args.fd is not None:
        sock, stream = _socket_stream(args.fd)
    else:
        sock, stream = _socket_stream_connect(args.sock_path)
    dl = _deadline_helpers(sock, args.deadline_s)
    P.send_control(stream, P.MsgType.READY, {"worker": FAMILY})
    state = None
    try:
        while True:
            message, body = P.recv_control(stream, **dl)
            if message == P.MsgType.BUILD:
                if state is not None:
                    raise P.ProtocolError("R1 candidate may be built only once")
                try:
                    state, evidence = _build(body)
                    P.send_control(stream, P.MsgType.BUILD_OK, evidence)
                except Exception as exc:
                    P.send_control(stream, P.MsgType.BUILD_ERR, {"error": repr(exc)})
                    return 2
            elif message == P.MsgType.RUN:
                if state is None:
                    raise P.ProtocolError("R1 candidate RUN preceded BUILD")
                try:
                    _run(state, body, stream, dl)
                except Exception as exc:
                    P.send_control(stream, P.MsgType.RUN_ERR, {"error": repr(exc)})
                    return 3
            elif message == P.MsgType.SHUTDOWN:
                P.send_control(stream, P.MsgType.BYE, {})
                return 0
            else:
                raise P.ProtocolError(
                    f"R1 candidate received illegal message {message}"
                )
    finally:
        try:
            stream.close()
        finally:
            sock.close()


if __name__ == "__main__":
    raise SystemExit(main())
