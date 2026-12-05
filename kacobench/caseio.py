# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Load case definitions (``meta.json``) and their policy defaults.

Formal L1 inputs use their declared generator binding. L2 inputs use validated
materialized panels; public self-check proxies remain separate from formal
evaluation. L3 cases declare checkpoint and dataset
recipes for task-quality evaluation. Assets are prepared separately.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# Benchmark-wide uniform L3 quality floor: the maximum absolute relative difference between the
# candidate and reference task metrics. This is a SINGLE
# policy constant, not a per-case difficulty knob — L3 case folders do NOT commit a
# ``thresholds.relative_metric_error`` field. The current 0.01 value is a benchmark-defined
# quality budget; it is not presented as an empirically calibrated or universal threshold.
# Overridable per run via ``--l3-quality-constraint``; the override never
# edits a committed case.
DEFAULT_RELATIVE_METRIC_ERROR = 0.01


@dataclass
class CaseBundle:
    root: Path
    meta: dict[str, Any]

    @property
    def problem_id(self) -> str:
        return str(self.meta.get("problem_id", self.root.parent.name))

    @property
    def case_id(self) -> str:
        return str(self.meta.get("case_id", self.root.name))

    @property
    def input_kind(self) -> str:
        return str(self.meta.get("input_kind", "random"))

    @property
    def metric_error(self) -> float:
        """The uniform L3 quality floor (max relative task-metric error), as a policy default.

        This is a SINGLE benchmark-wide policy constant (``DEFAULT_RELATIVE_METRIC_ERROR`` = 0.01),
        not carried per case: L3 case folders do not commit
        a ``thresholds.relative_metric_error`` field, and this default is the one source of truth. A
        case MAY still pin its own value in ``thresholds.relative_metric_error`` as a deliberate
        per-case exception, but the live L3 suite carries none. A run
        may override it with ``--l3-quality-constraint``; the override never edits the committed case.
        """
        committed = self.meta.get("thresholds", {}).get("relative_metric_error")
        return (
            float(committed) if committed is not None else DEFAULT_RELATIVE_METRIC_ERROR
        )

    def metric_thresholds(self) -> dict[str, float]:
        """The L3 task-accuracy gate dict, with the uniform policy floor merged in.

        Returns ``{"relative_metric_error": <committed-or-policy-default>}`` so the gate is always
        populated even when the meta omits the (policy-level) field. Tensor cases never call this
        — their cosine/relative_l2 gate stays in :attr:`thresholds`.
        """
        return {"relative_metric_error": self.metric_error}

    @property
    def timing(self) -> dict[str, int]:
        """Warmup/repeat budget for this case, from the central per-level policy.

        Case folders do not store their own ``timing`` block; the budget comes
        from ``kacobench.timing.LEVEL_TIMING`` keyed by ``meta["level"]``.
        """
        from .timing import timing_for_level

        return timing_for_level(str(self.meta.get("level", "")))


def load_case(case_dir: str | Path) -> CaseBundle:
    root = Path(case_dir).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"case folder not found: {root}")

    meta_path = root / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"missing meta.json in {root}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return CaseBundle(root=root, meta=meta)
