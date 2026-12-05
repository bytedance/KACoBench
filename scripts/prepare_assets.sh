#!/bin/sh
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
PREPARE_PYTHON=${KACO_PREPARE_PYTHON:-"$REPO_ROOT/.venv/bin/python"}
if [ ! -x "$PREPARE_PYTHON" ]; then
  echo "KACo environment not found: $PREPARE_PYTHON. Run make setup first." >&2
  exit 2
fi
export PYTHONNOUSERSITE=1
exec "$PREPARE_PYTHON" "$SCRIPT_DIR/assets/prepare_assets.py" "$@"
