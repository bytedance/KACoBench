# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Read download definitions used by the repository's preparation scripts."""

import json
from pathlib import Path

# The pinned JSON recipes live beside this module (package data of kacobench.data_assets).
RECIPE_DIR = Path(__file__).resolve().parent / "recipes"


def load_recipe(name: str) -> dict:
    path = RECIPE_DIR / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))
