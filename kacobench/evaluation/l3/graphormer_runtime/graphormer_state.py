# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Trusted loader for the official PCQM4Mv2 Graphormer checkpoint state."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
import types
from typing import Any


PREFIX = "encoder."


class _OpaqueOmegaConf:
    """State-only target for the five OmegaConf classes in the trusted file."""

    def __new__(cls, *args: Any, **kwargs: Any) -> "_OpaqueOmegaConf":
        return super().__new__(cls)

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._pickle_state = state


@contextmanager
def _temporary_omegaconf_pickle_shim() -> Any:
    """Provide only old checkpoint class names, then restore ``sys.modules``."""

    module_names = (
        "omegaconf",
        "omegaconf.dictconfig",
        "omegaconf.base",
        "omegaconf.nodes",
        "omegaconf.listconfig",
    )
    absent = object()
    previous = {name: sys.modules.get(name, absent) for name in module_names}
    modules = {name: types.ModuleType(name) for name in module_names}
    for name, module in modules.items():
        sys.modules[name] = module
    for module_name, class_name in (
        ("omegaconf.dictconfig", "DictConfig"),
        ("omegaconf.base", "ContainerMetadata"),
        ("omegaconf.base", "Metadata"),
        ("omegaconf.nodes", "AnyNode"),
        ("omegaconf.listconfig", "ListConfig"),
    ):
        shim_class = type(class_name, (_OpaqueOmegaConf,), {"__module__": module_name})
        setattr(modules[module_name], class_name, shim_class)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is absent:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


def load_trusted_official_state(checkpoint: str | Path) -> dict[str, Any]:
    """Load the official pickle checkpoint from the trusted, version-pinned cache.

    The original payload embeds OmegaConf metadata.  A temporary state-only shim
    resolves those five class names; OmegaConf is not a runtime dependency.
    """

    import torch

    with _temporary_omegaconf_pickle_shim():
        payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    if type(payload) is not dict or type(payload.get("model")) is not dict:
        raise ValueError("checkpoint does not contain the official model mapping")
    state = payload["model"]
    return state
