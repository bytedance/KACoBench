# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# KACoBench convenience targets — one short invocation per documented step (README "Getting
# started"; docs/tutorial.md#1-install-the-runtime). Every target runs
# THROUGH the uv environment by default (you never `activate`); override with RUN=, e.g.
# `make RUN="conda run -n <env> python" smoke` to use your own GPU/conda interpreter. --locked makes
# uv FAIL on a stale lock rather than silently re-resolving.
#
# LOCAL STATE: all machine-local, gitignored state lives under <repo>/.kaco/ — the containment config
# (.kaco/local.json) AND the HF / uv download caches. Every invocation routes its uv cache
# (UV_CACHE_DIR) and HF caches (HF_HOME / HF_DATASETS_CACHE / HF_MODULES_CACHE) to .kaco/,
# command-level (never exported), so a KACo run never writes into ~/.cache.
KACO_STATE := .kaco
ASSET_ROOT ?=
PREPARE_ASSET_ROOT = $(if $(strip $(ASSET_ROOT)),$(ASSET_ROOT),$(CURDIR)/$(KACO_STATE)/assets)
# INSTALL_ROOT: where `make setup` installs the environments (layout: kacobench/runtime_env.py).
# The default is this checkout (development). kaco-containment-setup.sh runs the same targets with
# INSTALL_ROOT=<external runtime dir> EDITABLE=0 for official mode, so both modes share one install
# procedure and differ only in location.
INSTALL_ROOT ?= .
EDITABLE ?= 1
VENV := $(INSTALL_ROOT)/.venv
VENV_PYTHON := $(VENV)/bin/python
KACOBENCH_INSTALL := $(if $(filter 1,$(EDITABLE)),-e .,.)
OCTO_VENV := $(INSTALL_ROOT)/$(KACO_STATE)/envs/octo
OCTO_PYTHON := $(OCTO_VENV)/bin/python
TRANSFORMERS_4_46_VENV := $(INSTALL_ROOT)/$(KACO_STATE)/envs/transformers-4.46
TRANSFORMERS_4_46_PYTHON := $(TRANSFORMERS_4_46_VENV)/bin/python
BM25_VENV := $(INSTALL_ROOT)/$(KACO_STATE)/envs/bm25
FLASH_ATTN_MAX_JOBS ?= 2
FLASH_ATTN_CUDA_ARCHS ?=
POPPLER_RUNTIME := $(INSTALL_ROOT)/$(KACO_STATE)/runtimes/poppler
PLAYWRIGHT_RUNTIME := $(INSTALL_ROOT)/$(KACO_STATE)/runtimes/playwright

UV_CACHE := UV_CACHE_DIR=$(KACO_STATE)/uv-cache
HF_ENV := HF_HOME=$(KACO_STATE)/hf HF_DATASETS_CACHE=$(KACO_STATE)/hf/datasets HF_MODULES_CACHE=$(KACO_STATE)/hf/modules
# RUN is the full python invoker used by every target: repo-local uv + HF caches, then `uv run`.
RUN ?= $(UV_CACHE) $(HF_ENV) uv run --locked --no-sync python

# PROXY: optional command-level HTTP(S) proxy for the network install/download steps (default EMPTY,
# never exported). On a network-restricted machine, PROXY=<url> lets uv/HF reach the lock's PUBLIC PyPI
# sources through your proxy WITHOUT changing the resolved source (repointing the index breaks
# `--locked`). Example: PROXY=http://proxy:8080 make setup
PROXY ?=
ifneq ($(strip $(PROXY)),)
PROXY_ENV := https_proxy=$(PROXY) http_proxy=$(PROXY)
else
PROXY_ENV :=
endif

.PHONY: help setup setup-default setup-transformers-4.46 setup-octo setup-bm25 setup-poppler setup-olmocr-scorer setup-pip materialize-l2 verify-inputs l3-cache assets assets-default smoke

help:
	@echo "KACoBench make targets (run through 'uv run --locked' by default; override with RUN=...):"
	@echo "  setup     - install the main .venv, model compatibility envs, and repo-local Poppler runtime"
	@echo "  setup-pip - pip fallback install (maintainer/dev only; prefer make setup)"
	@echo "  materialize-l2 - prepare grader and self-check L2 inputs (same as ./scripts/prepare_l2_inputs.sh)"
	@echo "  verify-inputs - verify prepared L2 panel packages"
	@echo "  l3-cache  - prepare sources, weights, data and L3 panels (same as ./scripts/prepare_assets.sh)"
	@echo "  assets    - create/link the movable asset directory only; no downloads or materialization"
	@echo "  smoke     - quick installation check (identity mode; grades nothing)"

# setup — the single INSTALL entry: check uv, build a --system-site-packages venv (--clear = retriable)
# so the machine's SYSTEM torch/triton are visible, then install the project plus the exact non-Torch
# GPU/L2/L3 versions in requirements/gpu.txt. If the machine configures a pip index, use it
# automatically; otherwise use normal PyPI. No wheelhouse/profile is involved.
setup: setup-default setup-transformers-4.46 setup-octo setup-poppler setup-olmocr-scorer setup-bm25
	@echo ""
	@echo "Environment ready. Next: ./scripts/prepare_assets.sh /path/to/kaco-assets"

setup-default:
	@command -v uv >/dev/null 2>&1 || { \
	  echo "error: 'uv' is not installed. Install it, then re-run 'make setup':"; \
	  echo "    curl -LsSf https://astral.sh/uv/install.sh | sh   # or: pipx install uv / pip install uv"; \
	  echo "  (see https://docs.astral.sh/uv/getting-started/installation/)"; \
	  exit 1; }
	$(UV_CACHE) uv venv --python 3.11 --system-site-packages --clear "$(VENV)"
	@set -eu; index="$$(python3 -m pip config get global.index-url 2>/dev/null || true)"; \
	  if test -n "$$index"; then index_args="--default-index $$index"; else index_args=""; fi; \
	  MAMBA_FORCE_BUILD=TRUE CAUSAL_CONV1D_FORCE_BUILD=TRUE $(PROXY_ENV) $(UV_CACHE) uv pip install --python "$(VENV_PYTHON)" --no-deps --no-build-isolation $$index_args -r requirements/gpu.txt; \
	  $(PROXY_ENV) $(UV_CACHE) uv pip install --python "$(VENV_PYTHON)" --no-build-isolation $$index_args 'mistral-common[image]==1.10.0' 'soxr==0.5.0.post1'; \
	  $(PROXY_ENV) $(UV_CACHE) uv pip install --python "$(VENV_PYTHON)" --no-deps --no-build-isolation $$index_args $(KACOBENCH_INSTALL)
	@echo ""
	@echo "GPU deps installed (torch/triton reused from system site-packages, never re-resolved)."
	@echo "Verifying PyTorch and CUDA..."
	PYTHONNOUSERSITE=1 "$(VENV_PYTHON)" -c 'import sys, torch; available = torch.cuda.is_available(); print("PyTorch:", torch.__version__, "CUDA available:", available); sys.exit(0 if available else "CUDA is unavailable. Install a CUDA-compatible PyTorch build and check GPU access.")'

# Octo v0.1.0 intentionally keeps its proven JAX/Flax/TensorFlow versions in a
# second venv; kacobench itself is installed into it (without dependencies) for the worker. It shares assets with the main environment but never
# participates in ordinary dependency resolution. L2/L3 dispatch selects this
# interpreter automatically only for R1; users never activate or name it.
setup-octo:
	$(UV_CACHE) uv venv --python 3.11 --clear "$(OCTO_VENV)"
	@set -eu; index="$$(python3 -m pip config get global.index-url 2>/dev/null || true)"; \
	  if test -n "$$index"; then index_args="--default-index $$index"; else index_args=""; fi; \
	  $(PROXY_ENV) $(UV_CACHE) uv pip install --python "$(OCTO_PYTHON)" $$index_args 'setuptools==80.9.0'; \
	  $(PROXY_ENV) $(UV_CACHE) uv pip install --python "$(OCTO_PYTHON)" --no-build-isolation $$index_args -r requirements/octo.txt; \
	  $(PROXY_ENV) $(UV_CACHE) uv pip install --python "$(OCTO_PYTHON)" --no-deps $$index_args $(KACOBENCH_INSTALL)
	@set -eu; wheel=""; \
	  if test -e assets/checkpoints; then \
	    checkpoint_root="$$(cd assets/checkpoints && pwd -P)"; \
	    asset_root="$$(dirname "$$checkpoint_root")"; \
	    wheel="$$(find "$$asset_root" -type f -name 'jaxlib-0.4.20+cuda12.cudnn89-cp311-cp311-manylinux2014_x86_64.whl' -print -quit 2>/dev/null || true)"; \
	  fi; \
	  if test -n "$$wheel"; then \
	    echo "Reusing Octo CUDA jaxlib: $$wheel"; source="$$wheel"; \
	  else \
	    echo "Downloading Octo CUDA jaxlib from the official JAX release source"; \
	    source='https://storage.googleapis.com/jax-releases/cuda12/jaxlib-0.4.20%2Bcuda12.cudnn89-cp311-cp311-manylinux2014_x86_64.whl'; \
	  fi; \
	  $(PROXY_ENV) $(UV_CACHE) uv pip install --python "$(OCTO_PYTHON)" --no-deps "$$source"
	@PYTHONNOUSERSITE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false "$(OCTO_PYTHON)" -c 'import jax; devices=jax.devices(); assert any(device.platform == "gpu" for device in devices), devices; print("Octo JAX runtime ready:", devices)'

# Five frozen checkpoints require the Transformers 4.46 compatibility boundary.
# They share one proven environment rather than growing one venv per model.
# Dispatch selects it automatically during L2 materialization for M1-1, T3-2,
# V1, V5 and VD1; users never activate or name it. FlashAttention is reused
# from system site-packages when present. Otherwise setup installs it separately with bounded native-build
# parallelism so Ninja cannot exhaust a large machine's RAM/process table.
setup-transformers-4.46:
	$(UV_CACHE) uv venv --python 3.11 --system-site-packages --clear "$(TRANSFORMERS_4_46_VENV)"
	@set -eu; index="$$(python3 -m pip config get global.index-url 2>/dev/null || true)"; \
	  if test -n "$$index"; then index_args="--default-index $$index"; else index_args=""; fi; \
	  $(PROXY_ENV) $(UV_CACHE) uv pip install --python "$(TRANSFORMERS_4_46_PYTHON)" --reinstall --no-deps --no-build-isolation $$index_args -r requirements/transformers-4.46.txt; \
	  $(PROXY_ENV) $(UV_CACHE) uv pip install --python "$(TRANSFORMERS_4_46_PYTHON)" --no-deps $$index_args $(KACOBENCH_INSTALL)
	@PYTHONNOUSERSITE=1 "$(TRANSFORMERS_4_46_PYTHON)" -c 'import pathlib, sys, torch, triton; prefix=pathlib.Path(sys.prefix).resolve(); paths=(pathlib.Path(torch.__file__).resolve(), pathlib.Path(triton.__file__).resolve()); assert all(not path.is_relative_to(prefix) for path in paths), paths; print("Reusing host Torch/Triton:", torch.__version__, triton.__version__)'
	@set -eu; \
	  if PYTHONNOUSERSITE=1 "$(TRANSFORMERS_4_46_PYTHON)" -c 'import flash_attn' >/dev/null 2>&1; then \
	    echo "Reusing host FlashAttention from system site-packages"; \
	  else \
	    cached_wheel="$$(python3.11 -m pip cache list --format=abspath 'flash_attn-2.8.3*' 2>/dev/null | head -n 1 || true)"; \
	    if test -n "$$cached_wheel" && test -f "$$cached_wheel"; then \
	      echo "Reusing cached FlashAttention wheel: $$cached_wheel"; \
	      $(UV_CACHE) uv pip install --python "$(TRANSFORMERS_4_46_PYTHON)" --no-deps "$$cached_wheel"; \
	    else \
	      index="$$(python3 -m pip config get global.index-url 2>/dev/null || true)"; \
	      if test -n "$$index"; then index_args="--default-index $$index"; else index_args=""; fi; \
	      archs="$(FLASH_ATTN_CUDA_ARCHS)"; \
	      if test -z "$$archs"; then \
	        archs="$$(PYTHONNOUSERSITE=1 "$(TRANSFORMERS_4_46_PYTHON)" -c 'import sys, torch; supported={8:"80", 9:"90", 10:"100", 12:"120"}; majors=sorted({torch.cuda.get_device_capability(i)[0] for i in range(torch.cuda.device_count())}); majors or sys.exit("no CUDA GPU is visible; set FLASH_ATTN_CUDA_ARCHS explicitly"); unknown=[major for major in majors if major not in supported]; not unknown or sys.exit(f"unsupported CUDA compute capabilities: {unknown}"); print(";".join(supported[major] for major in majors))')"; \
	      fi; \
	      echo "No compatible host or cached FlashAttention found; compiling flash-attn==2.8.3 for CUDA architecture(s) $$archs with at most $(FLASH_ATTN_MAX_JOBS) jobs"; \
	      FLASH_ATTN_CUDA_ARCHS="$$archs" MAX_JOBS=$(FLASH_ATTN_MAX_JOBS) NVCC_THREADS=1 $(PROXY_ENV) $(UV_CACHE) uv pip install --python "$(TRANSFORMERS_4_46_PYTHON)" --no-deps --no-build-isolation $$index_args 'flash-attn==2.8.3'; \
	    fi; \
	  fi
	@PYTHONNOUSERSITE=1 "$(TRANSFORMERS_4_46_PYTHON)" -c 'import collections, collections.abc, importlib.metadata, pathlib, sys; [setattr(collections, name, getattr(collections.abc, name)) for name in ("Mapping", "MutableMapping", "Sequence") if not hasattr(collections, name)]; import addict, attrdict, diffusers, easydict, flash_attn, google.protobuf, peft, transformers; from diffusers import StableDiffusionPipeline; from pycocoevalcap.cider.cider import Cider; from transformers.models.llama.modeling_llama import LlamaFlashAttention2, LlamaSdpaAttention; from transformers.models.qwen2.modeling_qwen2 import Qwen2SdpaAttention; prefix=pathlib.Path(sys.prefix).resolve(); managed=("diffusers", "peft", "protobuf", "pycocoevalcap"); locations={name: pathlib.Path(importlib.metadata.distribution(name).locate_file("")).resolve() for name in managed}; assert all(path.is_relative_to(prefix) for path in locations.values()), locations; expected={"transformers":"4.46.3", "diffusers":"0.35.1", "peft":"0.17.0", "protobuf":"3.20.3", "pycocoevalcap":"1.2"}; observed={name: importlib.metadata.version(name) for name in expected}; assert observed == expected, observed; print("Transformers 4.46 environment ready:", observed)'

# BGE's original BM25 recipe uses an isolated Pyserini environment and Java 11+.
# Installing it cannot change the benchmark's Torch/Transformers versions.
setup-bm25:
	$(UV_CACHE) uv venv --python 3.11 --clear "$(BM25_VENV)"
	@set -eu; index="$$(python3 -m pip config get global.index-url 2>/dev/null || true)"; \
	  if test -n "$$index"; then index_args="--default-index $$index"; else index_args=""; fi; \
	  $(PROXY_ENV) $(UV_CACHE) uv pip install --python "$(BM25_VENV)/bin/python" $$index_args -r requirements/bm25.txt; \
	  $(PROXY_ENV) $(UV_CACHE) uv pip install --python "$(BM25_VENV)/bin/python" $$index_args --no-deps 'pyserini==0.12.0'


setup-poppler:
	PYTHONNOUSERSITE=1 "$(VENV_PYTHON)" scripts/assets/setup_poppler_runtime.py --runtime-dir "$(POPPLER_RUNTIME)"

setup-olmocr-scorer: setup-transformers-4.46 setup-poppler
	PLAYWRIGHT_BROWSERS_PATH="$(abspath $(PLAYWRIGHT_RUNTIME))" $(PROXY_ENV) "$(TRANSFORMERS_4_46_PYTHON)" -m playwright install chromium-headless-shell
	@PLAYWRIGHT_BROWSERS_PATH="$(abspath $(PLAYWRIGHT_RUNTIME))" LD_LIBRARY_PATH="$(abspath $(POPPLER_RUNTIME))/root/usr/lib/x86_64-linux-gnu:$(abspath $(POPPLER_RUNTIME))/root/lib/x86_64-linux-gnu" PYTHONNOUSERSITE=1 "$(TRANSFORMERS_4_46_PYTHON)" -c 'import fuzzysearch, rapidfuzz; from playwright.sync_api import sync_playwright; p=sync_playwright().start(); browser=p.chromium.launch(headless=True); browser.close(); p.stop(); print("olmOCR scorer runtime ready")'

# setup-pip — pip fallback (maintainer/dev only; prefer `make setup`). Does NOT install torch (system
# prerequisite on a GPU machine); `pip install -e .` pulls only the non-torch deps. macOS dev gets CPU torch.
setup-pip:
	PIP_NO_CACHE_DIR=1 python -m pip install -e .

# materialize-l2 — prepare both L2 input purposes (grader and public self-check).
materialize-l2:
	$(PROXY_ENV) ./scripts/prepare_l2_inputs.sh "$(PREPARE_ASSET_ROOT)"

verify-inputs:
	$(PROXY_ENV) $(RUN) scripts/l2_inputs/verify_inputs.py --all

# l3-cache — prepare every checkpoint and dataset declared by the active L3 cases. Existing local
# assets are reused first; missing public assets are downloaded/built. PROXY=<url> is optional.
l3-cache:
	$(PROXY_ENV) $(RUN) scripts/assets/prepare_assets.py "$(PREPARE_ASSET_ROOT)"

# assets — directory initialization only. Downloading L3 assets (`make l3-cache`) and
# executing source models (`make materialize-l2`) are separate steps.
assets: assets-default

assets-default:
	@python3 -c 'import sys; from pathlib import Path; from scripts.assets.prepare_assets import configure; configure(Path(sys.argv[1]).expanduser().resolve())' "$(PREPARE_ASSET_ROOT)"
	@echo "Using assets from $(PREPARE_ASSET_ROOT)"

# Quick installation check on one L1 case: identity mode imports the package, reads the case and
# runs the aggregation without grading anything. FINAL SCORE 1 / WIRE CHECK OK is the success signal.
smoke:
	$(RUN) -m kacobench.evaluation.grading.run_suite --identity --device cpu --case cases/l1/matrix_multiplication/dense_gemm/q_projection__batch1_decode
