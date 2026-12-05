#!/bin/sh
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

set -eu

usage() {
  cat <<'EOF'
Usage: ./scripts/prepare_l2_inputs.sh <asset-root> [options]

Prepare grader and public self-check L2 inputs from assets prepared by
prepare_assets.sh. Both stages use the existing L2 materialization pipeline.

Options forwarded to both stages:
  --device DEVICE       CUDA device (default: cuda:0)
  --source SLOT         Select a source slot; repeatable (default: all)
  --package PACKAGE_ID  Select a package; repeatable (default: all)
  --dry-run             Print both preflight reports without generating inputs
  -h, --help            Show this help

Outputs: <asset-root>/materialized_l2 and materialized_l2_self_check.
On failure, fix the reported problem and repeat the same command; validated
packages are reused by the existing pipeline. GPU execution is required.
EOF
}

if [ "$#" -eq 0 ]; then usage >&2; exit 2; fi
case "$1" in -h|--help) usage; exit 0 ;; esac
ASSET_ROOT=$1
shift

# Function-local positional arguments preserve the original argv for both runs.
DRY_RUN=0
validate_options() {
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --device|--source|--package)
        if [ "$#" -lt 2 ]; then echo "Missing value for $1" >&2; exit 2; fi
        shift 2 ;;
      --device=*|--source=*|--package=*) shift ;;
      --dry-run) DRY_RUN=1; shift ;;
      -h|--help) usage; exit 0 ;;
      *) echo "Unsupported option: $1. Use --help for supported options." >&2; exit 2 ;;
    esac
  done
}
validate_options "$@"

if [ ! -d "$ASSET_ROOT" ]; then
  echo "Asset root not found: $ASSET_ROOT. Run prepare_assets.sh first." >&2
  exit 2
fi
ASSET_ROOT=$(CDPATH= cd -- "$ASSET_ROOT" && pwd)
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
PYTHON="$REPO_ROOT/.venv/bin/python"
if [ ! -x "$PYTHON" ]; then
  echo "KACo environment not found: $PYTHON" >&2
  echo "install it first with: make setup" >&2
  exit 2
fi
export PYTHONNOUSERSITE=1
if [ "$DRY_RUN" -eq 1 ]; then set -- "$@" --json; fi

for purpose in grader self_check; do
  output="$ASSET_ROOT/materialized_l2"
  if [ "$purpose" = self_check ]; then output="${output}_self_check"; fi
  printf '\n[%s] %s\n' "$purpose" "$output"
  if "$PYTHON" "$SCRIPT_DIR/l2_inputs/prepare_inputs.py" "$@" \
      --cache-root "$ASSET_ROOT" --asset-root "$output" --panel-purpose "$purpose"; then
    :
  else
    status=$?
    echo "L2 $purpose stage failed (exit $status). Fix the error and repeat this command." >&2
    exit "$status"
  fi
done

if [ "$DRY_RUN" -eq 1 ]; then
  echo "Preflight reports printed; no inputs generated. Check their READY/BLOCKED statuses."
else
  echo "Both L2 purposes completed for the selected sources/packages."
fi
