#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# kaco-containment-setup.sh — provision nsjail-contained grading on a Linux GPU host (idempotent).
#
# Provisions the following under $KACO_BASE (default: a sibling of this checkout, `<repo>-containment`,
# OUTSIDE the 0700 answer repo; override KACO_BASE for another external path), each step a
# no-op if already done:
#   1. nsjail            - apt build deps, then Make-built from source into $NSJAIL_BIN.
#   2. low-priv users    - the agent user plus one candidate and one HumanEval-executor UID per
#                          grading slot (GPU), e.g. kacograder0..7 (no login shell, no sudo).
#                          Grades on different GPUs run in parallel under different UIDs.
#   3. read-only runtime - $KACO_RUNTIME_DIR: the same environments `make setup` installs (main,
#                          Transformers 4.46, Octo, Poppler, Playwright), built by the same Makefile
#                          targets with INSTALL_ROOT=$KACO_RUNTIME_DIR. Maintainer-owned,
#                          world-readable/executable, writable by nobody else.
#   4. asset permissions - on the asset root prepared by scripts/prepare_assets.sh (found through the
#                          checkout's assets/ links): public weights, sources and self-check inputs stay
#                          world-readable; label-bearing datasets and grader L2 inputs become 0700.
#                          Nothing is downloaded or copied.
#   5. grading checkout  - $KACO_GRADING_CHECKOUT: a maintainer-owned, 0700 clone of the answer repo
#                          the grading UID CANNOT read. MUST be a fresh path, never the live repo.
#
# Run it after `make setup`, scripts/prepare_assets.sh and scripts/prepare_l2_inputs.sh.
#
# No systemd or cgroup support is required. Process cleanup is host-PID process-scan in the
# harness (kacobench.sandbox.staging.kill_grading_user_procs), not a scope/cgroup.
#
# Network: package installs use the same `make setup` targets as development (and so the host's
# configured package index). Export PROXY=<url> if the host needs a proxy for package downloads
# and the GitHub clone of the nsjail source. nsjail is pinned to a real release tag
# (NSJAIL_REF, default 3.4). torch is a SYSTEM PREREQUISITE, exactly as for `make setup`.
#
# Usage (sudo-capable maintainer, from the KACo repo root):
#   bash kaco-containment-setup.sh
# Override paths via env; defaults keep everything under $KACO_BASE and OFF the live repo.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# KACO_BASE holds the containment runtime/caches/checkout. It MUST live OUTSIDE the 0700 answer repo,
# so by default we derive a sibling of THIS checkout (`<repo>-containment`) rather than hardcoding one
# machine's path. Override KACO_BASE to place it elsewhere (e.g. a big scratch disk). It must not be
# inside REPO_ROOT (checked below).
KACO_BASE="${KACO_BASE:-${REPO_ROOT}-containment}"
# Base names of the per-slot grading users; slot i uses "<base><i>". One slot per visible GPU by
# default (override KACO_GRADING_SLOTS).
KACO_GRADING_USER_BASE="${KACO_GRADING_USER:-kacograder}"
KACO_HUMANEVAL_EXECUTOR_USER_BASE="${KACO_HUMANEVAL_EXECUTOR_USER:-kacoexecutor}"
if [ -z "${KACO_GRADING_SLOTS:-}" ]; then
  KACO_GRADING_SLOTS="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)"
fi
[ "${KACO_GRADING_SLOTS:-0}" -ge 1 ] 2>/dev/null || KACO_GRADING_SLOTS=1
# The low-priv OS user the AGENT runs as (config run.agent_user, default kacoagent).
KACO_AGENT_USER="${KACO_AGENT_USER:-kacoagent}"
# KACO_NSJAIL_BIN is the same name the grader reads; NSJAIL_BIN is still accepted.
NSJAIL_BIN="${KACO_NSJAIL_BIN:-${NSJAIL_BIN:-$KACO_BASE/bin/nsjail}}"
NSJAIL_REF="${NSJAIL_REF:-3.4}"                         # pinned to a real nsjail release tag for reproducibility (Debian bookworm ships no package); override NSJAIL_REF for a newer tag
KACO_RUNTIME_DIR="${KACO_RUNTIME_DIR:-$KACO_BASE/runtime}"
KACO_GRADING_CHECKOUT="${KACO_GRADING_CHECKOUT:-$KACO_BASE/answers}"
# The asset root prepared by scripts/prepare_assets.sh, found through this checkout's assets/ links
# (override KACO_ASSET_ROOT). The official caches ARE its directories; nothing is copied:
#   * checkpoints = PUBLIC weights -> world-readable, shared read-only.
#   * datasets    = LABEL-bearing  -> 0700 maintainer-only; the harness projects only the current
#                   case's recipe into a per-case scoring dir (the global cache is never opened).
#   * materialized_l2 = grader L2 inputs -> 0700; contained grading projects the case's packages.
if [ -z "${KACO_ASSET_ROOT:-}" ] && [ -e "$REPO_ROOT/assets/checkpoints" ]; then
  KACO_ASSET_ROOT="$(dirname "$(readlink -f "$REPO_ROOT/assets/checkpoints")")"
fi
KACO_ASSET_ROOT="${KACO_ASSET_ROOT:-}"
KACO_CHECKPOINT_CACHE="${KACO_CHECKPOINT_CACHE:-${KACO_ASSET_ROOT:+$KACO_ASSET_ROOT/checkpoints}}"
KACO_DATASET_CACHE="${KACO_DATASET_CACHE:-${KACO_ASSET_ROOT:+$KACO_ASSET_ROOT/datasets/eval}}"
PROXY="${PROXY:-}"
NO_PROXY_HOSTS="${NO_PROXY:-localhost,127.0.0.1}"

# PROXY non-empty -> export http(s)_proxy for the git clone only (apt uses the box's own mirror).
if [ -n "$PROXY" ]; then
  GIT_PROXY_ENV=(env "http_proxy=$PROXY" "https_proxy=$PROXY" "no_proxy=$NO_PROXY_HOSTS")
else
  GIT_PROXY_ENV=(env)
fi

log() { printf '[setup] %s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

# Refuse to point the (0700-locked) grading checkout at the live repo or an existing NON-EMPTY dir
# that we didn't create — a mistake here would lock the maintainer out of their own tree.
guard_checkout_path() {
  local real_repo real_co
  real_repo="$(cd "$REPO_ROOT" && pwd -P)"
  if [ -e "$KACO_GRADING_CHECKOUT" ] && [ -n "$(ls -A "$KACO_GRADING_CHECKOUT" 2>/dev/null)" ] \
     && [ ! -f "$KACO_GRADING_CHECKOUT/.kaco_grading_checkout" ]; then
    echo "refusing: KACO_GRADING_CHECKOUT=$KACO_GRADING_CHECKOUT is non-empty and not a prior kaco checkout"; exit 1
  fi
  real_co="$(cd "$(dirname "$KACO_GRADING_CHECKOUT")" && pwd -P)/$(basename "$KACO_GRADING_CHECKOUT")"
  if [ "$real_co" = "$real_repo" ]; then
    echo "refusing: KACO_GRADING_CHECKOUT must NOT be the live repo ($real_repo)"; exit 1
  fi
  case "$real_co" in
    "$real_repo"/*) echo "refusing: KACO_GRADING_CHECKOUT must be OUTSIDE the live repo"; exit 1 ;;
  esac
}

# ---------------------------------------------------------------------------
# 1) nsjail from source (apt deps + Make build). Idempotent: skip if binary exists.
# ---------------------------------------------------------------------------
install_nsjail() {
  if [ -x "$NSJAIL_BIN" ]; then
    log "nsjail already built at $NSJAIL_BIN"
    return
  fi
  log "installing nsjail build deps via apt"
  sudo apt-get update
  sudo apt-get install -y bison flex libprotobuf-dev libnl-route-3-dev \
    libtool pkg-config protobuf-compiler git build-essential
  log "building nsjail ($NSJAIL_REF) from source (github${PROXY:+ via PROXY=$PROXY})"
  local src; src="$(mktemp -d)"
  # Clone WITH submodules under the proxy — nsjail vendors kafel/protobuf as git submodules that its
  # Makefile fetches during the build; a top-level-only clone leaves make to fetch them WITHOUT the
  # proxy and fail on hosts that reach GitHub only through the proxy.
  "${GIT_PROXY_ENV[@]}" git clone --depth=1 --branch "$NSJAIL_REF" --recurse-submodules \
    --shallow-submodules https://github.com/google/nsjail.git "$src"
  # Run make UNDER the proxy env too, so any submodule (re)fetch its Makefile triggers also succeeds.
  "${GIT_PROXY_ENV[@]}" make -C "$src" -j4
  sudo mkdir -p "$(dirname "$NSJAIL_BIN")"
  sudo install -m 755 "$src/nsjail" "$NSJAIL_BIN"
  rm -rf "$src"
  "$NSJAIL_BIN" --help >/dev/null 2>&1 && log "nsjail OK: $NSJAIL_BIN"
}

# ---------------------------------------------------------------------------
# 2) agent, candidate and HumanEval-executor users (no login, no sudo). Idempotent.
# ---------------------------------------------------------------------------
create_grading_user() {
  local user
  local slot users=("$KACO_AGENT_USER")
  for ((slot = 0; slot < KACO_GRADING_SLOTS; slot++)); do
    users+=("$KACO_GRADING_USER_BASE$slot" "$KACO_HUMANEVAL_EXECUTOR_USER_BASE$slot")
  done
  for user in "${users[@]}"; do
    if id "$user" >/dev/null 2>&1; then
      log "low-priv user '$user' already exists (uid $(id -u "$user"))"
    else
      log "creating low-priv user '$user' (system, no login shell)"
      sudo useradd -r -M -s /usr/sbin/nologin "$user"
    fi
  done
}

# ---------------------------------------------------------------------------
# 3) read-only runtime: the `make setup` environments, installed outside the checkout.
#    Same targets and pins as development; only INSTALL_ROOT differs, and kacobench is installed as
#    a regular (non-editable) package because the checkout itself becomes unreadable (0700).
# ---------------------------------------------------------------------------
build_runtime() {
  log "building the read-only runtime at $KACO_RUNTIME_DIR with the make setup targets"
  sudo mkdir -p "$KACO_RUNTIME_DIR"
  sudo chown -R "$(id -un):$(id -gn)" "$KACO_RUNTIME_DIR"
  make -C "$REPO_ROOT" INSTALL_ROOT="$KACO_RUNTIME_DIR" EDITABLE=0 PROXY="$PROXY" \
    setup-default setup-transformers-4.46 setup-octo setup-poppler setup-olmocr-scorer \
    || { echo "FAIL: runtime install failed (see the make output above)"; exit 1; }
  # Maintainer owns; group/other READ+EXECUTE but NOT WRITE: the agent and grading users run it
  # and cannot modify it.
  sudo chmod -R a+rX,go-w "$KACO_RUNTIME_DIR"
  log "runtime ready ($KACO_RUNTIME_DIR, read-only to the agent and grading users)"
}

# ---------------------------------------------------------------------------
# 4) asset permissions on the prepared asset root (no downloads, no copies).
# ---------------------------------------------------------------------------
prepare_asset_permissions() {
  if [ -z "$KACO_ASSET_ROOT" ] || [ ! -d "$KACO_ASSET_ROOT" ]; then
    echo "FAIL: no prepared asset root found. Run scripts/prepare_assets.sh /path/to/kaco-assets first"
    echo "      (it links $REPO_ROOT/assets), or set KACO_ASSET_ROOT."
    exit 1
  fi
  # The checkout becomes 0700 below, so an asset root inside it would be unreachable for the agent
  # and grading users. Refuse it here with the reason instead of failing later.
  local _assets_abs _repo_abs
  _assets_abs="$(cd "$KACO_ASSET_ROOT" && pwd -P)"
  _repo_abs="$(cd "$REPO_ROOT" && pwd -P)"
  case "$_assets_abs/" in
    "$_repo_abs"/*)
      echo "FAIL: the asset directory ($_assets_abs) is inside the checkout; official mode makes the checkout readable only by you."
      echo "      Move it outside, remove the old links under assets/, then run: make assets ASSET_ROOT=<new path>"
      exit 1 ;;
  esac
  log "setting asset permissions under $KACO_ASSET_ROOT"
  sudo chmod a+rx "$KACO_ASSET_ROOT"
  local d
  # Public: weights, pinned sources and the public self-check L2 inputs.
  for d in checkpoints sources materialized_l2_self_check; do
    [ -e "$KACO_ASSET_ROOT/$d" ] && sudo chmod -R a+rX,go-w "$KACO_ASSET_ROOT/$d"
  done
  # Private: every dataset (raw downloads and evaluation panels, which hold labels) and the grader
  # L2 inputs. Only the maintainer reads them; grading projects the current case's share.
  for d in datasets materialized_l2; do
    if [ -e "$KACO_ASSET_ROOT/$d" ]; then
      sudo chown "$(id -un):$(id -gn)" "$KACO_ASSET_ROOT/$d"
      sudo chmod 0700 "$KACO_ASSET_ROOT/$d"
    fi
  done
  log "assets ready (weights/sources/self-check inputs readable; datasets and grader L2 inputs 0700)"
}

# ---------------------------------------------------------------------------
# 5) protected grading checkout: 0700, maintainer-owned, UID cannot read answers/.git.
# ---------------------------------------------------------------------------
prepare_checkout() {
  guard_checkout_path
  log "preparing protected grading checkout at $KACO_GRADING_CHECKOUT"
  if [ ! -e "$KACO_GRADING_CHECKOUT" ] || [ -z "$(ls -A "$KACO_GRADING_CHECKOUT" 2>/dev/null)" ]; then
    sudo mkdir -p "$KACO_GRADING_CHECKOUT"
    sudo chown "$(id -un):$(id -gn)" "$KACO_GRADING_CHECKOUT"
    if [ -d "$REPO_ROOT/.git" ]; then
      git clone "$REPO_ROOT" "$KACO_GRADING_CHECKOUT"
    else
      # Source has no .git (e.g. an rsync'd tree). Copy the answer-bearing tree directly; the point
      # is that the grading UID cannot read it, not that it is a git clone. Exclude heavy caches.
      log "source has no .git; rsync-copying the tree into the checkout"
      rsync -a --exclude '.venv/' --exclude '__pycache__/' --exclude '*.pyc' --exclude '.kaco/' \
        "$REPO_ROOT"/ "$KACO_GRADING_CHECKOUT"/
    fi
  else
    log "checkout already populated at $KACO_GRADING_CHECKOUT; leaving contents as-is"
  fi
  # Marker so a re-run recognizes this as our checkout (written before the 0700 lock).
  touch "$KACO_GRADING_CHECKOUT/.kaco_grading_checkout" 2>/dev/null || \
    sudo touch "$KACO_GRADING_CHECKOUT/.kaco_grading_checkout"
  sudo chown -R "$(id -un):$(id -gn)" "$KACO_GRADING_CHECKOUT"
  sudo chmod -R go-rwx "$KACO_GRADING_CHECKOUT"
  sudo chmod 0700 "$KACO_GRADING_CHECKOUT"
  log "grading checkout locked 0700 (unreadable by the grading users)"
}

# ---------------------------------------------------------------------------
# 6) lock the SOURCE answer trees so the grading UID cannot read them.
#     The worker runs from the RUNTIME venv (kacobench installed there), NOT from REPO_ROOT, so the
#     source repo the maintainer builds from is pure answer material to the grading UID. With
#     --chroot / (host mount ns) the jail can see the whole host FS, so isolation is by PERMISSION:
#     any world/group-readable answer tree is a leak. Lock REPO_ROOT to 0700 maintainer-only (the
#     private assets are locked by prepare_asset_permissions). Workers import from the runtime venv.
# ---------------------------------------------------------------------------
lock_answer_trees() {
  local trees="$REPO_ROOT"
  for t in $trees; do
    [ -e "$t" ] || continue
    # Never lock the runtime or checkout here (handled with their own perms).
    case "$(cd "$t" 2>/dev/null && pwd -P)" in
      "$(cd "$KACO_RUNTIME_DIR" 2>/dev/null && pwd -P)"|"$(cd "$KACO_GRADING_CHECKOUT" 2>/dev/null && pwd -P)") continue ;;
    esac
    sudo chown "$(id -un):$(id -gn)" "$t"
    sudo chmod 0700 "$t"
    log "locked answer tree 0700 (unreadable by the grading users): $t"
  done
}

verify_public_assets() {
  # The chmod in prepare_asset_permissions does not follow symlinks. If the asset root links to files
  # elsewhere (a shared cache, an older asset copy), those targets keep their own permissions; a
  # weight the agent or the grader cannot read only shows up later as a failed case. Walk every
  # public tree as the low-privilege users, following links, and stop on the first unreadable entry.
  # find exits non-zero on a permission error; `|| true` keeps set -e/pipefail from exiting before
  # the message below is printed.
  local user d bad
  for user in "$KACO_AGENT_USER" "${KACO_GRADING_USER_BASE}0"; do
    for d in checkpoints sources materialized_l2_self_check; do
      [ -e "$KACO_ASSET_ROOT/$d" ] || continue
      bad="$(sudo -u "$user" find -L "$KACO_ASSET_ROOT/$d" \
        \( -type d \( ! -readable -o ! -executable \) -print \) -o \
        \( -type f ! -readable -print \) 2>&1 | head -5 || true)"
      if [ -n "$bad" ]; then
        echo "FAIL: $user cannot read part of $KACO_ASSET_ROOT/$d (symlink targets keep their own"
        echo "      permissions; make them world-readable, e.g. chmod -R a+rX on the link targets):"
        printf '      %s\n' "$bad"
        exit 1
      fi
    done
  done
  log "OK: public assets (weights, sources, self-check inputs) readable by $KACO_AGENT_USER and the grading users"
}

verify() {
  # Run every low-privilege probe from a neutral directory: the checkout is 0700 by now.
  cd /
  verify_public_assets
  local slot
  for ((slot = 0; slot < KACO_GRADING_SLOTS; slot++)); do
    KACO_GRADING_USER="$KACO_GRADING_USER_BASE$slot"
    KACO_HUMANEVAL_EXECUTOR_USER="$KACO_HUMANEVAL_EXECUTOR_USER_BASE$slot"
    log "verify: grading slot $slot ($KACO_GRADING_USER, $KACO_HUMANEVAL_EXECUTOR_USER)"
    verify_slot
  done
}

verify_slot() {
  log "verify: grading UID cannot read the answer checkout..."
  if sudo -u "$KACO_GRADING_USER" sh -c "ls '$KACO_GRADING_CHECKOUT' >/dev/null 2>&1"; then
    echo "FAIL: $KACO_GRADING_USER can list $KACO_GRADING_CHECKOUT (isolation broken!)"; exit 1
  fi
  log "OK: checkout unreadable/untraversable by $KACO_GRADING_USER"
  if sudo -u "$KACO_HUMANEVAL_EXECUTOR_USER" sh -c "ls '$KACO_GRADING_CHECKOUT' >/dev/null 2>&1"; then
    echo "FAIL: $KACO_HUMANEVAL_EXECUTOR_USER can list $KACO_GRADING_CHECKOUT (isolation broken!)"; exit 1
  fi
  log "OK: checkout unreadable/untraversable by $KACO_HUMANEVAL_EXECUTOR_USER"
  log "verify: grading UID cannot read the SOURCE answer tree ($REPO_ROOT)..."
  if sudo -u "$KACO_GRADING_USER" sh -c "ls '$REPO_ROOT/cases' >/dev/null 2>&1"; then
    echo "FAIL: $KACO_GRADING_USER can read $REPO_ROOT/cases (answer leak!)"; exit 1
  fi
  log "OK: source answer tree unreadable by $KACO_GRADING_USER"
  if sudo -u "$KACO_HUMANEVAL_EXECUTOR_USER" sh -c "ls '$REPO_ROOT/cases' >/dev/null 2>&1"; then
    echo "FAIL: $KACO_HUMANEVAL_EXECUTOR_USER can read $REPO_ROOT/cases (answer leak!)"; exit 1
  fi
  log "OK: source answer tree unreadable by $KACO_HUMANEVAL_EXECUTOR_USER"
  log "verify: grading UID can execute the runtime python..."
  if ! sudo -u "$KACO_GRADING_USER" test -x "$KACO_RUNTIME_DIR/.venv/bin/python3"; then
    echo "FAIL: $KACO_GRADING_USER cannot execute the runtime python"; exit 1
  fi
  log "OK: runtime executable by $KACO_GRADING_USER"
  if ! sudo -u "$KACO_HUMANEVAL_EXECUTOR_USER" test -x "$KACO_RUNTIME_DIR/.venv/bin/python3"; then
    echo "FAIL: $KACO_HUMANEVAL_EXECUTOR_USER cannot execute the runtime python"; exit 1
  fi
  log "OK: runtime executable by $KACO_HUMANEVAL_EXECUTOR_USER"
  log "verify: grading UID can import the full scoring stack from the runtime..."
  # The subprocess runs the FULL run_case: it MUST be able to import kacobench (oracle/dispatch/
  # caseio + the grading stack) from the runtime.
  if ! sudo -u "$KACO_GRADING_USER" "$KACO_RUNTIME_DIR/.venv/bin/python3" -c \
      "import kacobench.evaluation.grading.run_case, kacobench.evaluation.grading.containment.grade_contained" 2>/dev/null; then
    echo "FAIL: grading UID cannot import the scoring stack (kacobench) from the runtime"; exit 1
  fi
  log "OK: grading UID imports the scoring stack from the runtime"
  # L3 real-checkpoint grading needs transformers/datasets/safetensors AND working CUDA, all as the
  # GRADING UID (the account that actually runs the jailed grade) — verify here so a broken L3 stack
  # fails at setup, not mid-grade. safetensors/numpy came with the runtime install; transformers/
  # datasets with the L3 extras.
  if ! sudo -u "$KACO_GRADING_USER" "$KACO_RUNTIME_DIR/.venv/bin/python3" -c \
      "import torch, transformers, datasets, safetensors" 2>/dev/null; then
    echo "FAIL: grading UID cannot import the L3 stack (torch/transformers/datasets/safetensors) from the runtime"; exit 1
  fi
  if ! sudo -u "$KACO_GRADING_USER" "$KACO_RUNTIME_DIR/.venv/bin/python3" -c \
      "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    echo "FAIL: grading UID sees no CUDA (torch.cuda.is_available() is False) — official timing/L3 grading needs a working GPU"; exit 1
  fi
  log "OK: grading UID imports the L3 stack (torch/transformers/datasets/safetensors) and CUDA is available"
  log "verify: L3 checkpoint cache is READABLE by the grading UID (public weights, shared read-only)..."
  if [ -d "$KACO_CHECKPOINT_CACHE" ] && ! sudo -u "$KACO_GRADING_USER" test -r "$KACO_CHECKPOINT_CACHE"; then
    echo "FAIL: $KACO_GRADING_USER cannot read $KACO_CHECKPOINT_CACHE (public checkpoint cache must be shared read-only)"; exit 1
  fi
  log "OK: checkpoint cache readable by $KACO_GRADING_USER"
  log "verify: L3 dataset cache is UNREADABLE by the grading UID (holds labels; only per-case projection is exposed)..."
  if [ -d "$KACO_DATASET_CACHE" ] && sudo -u "$KACO_GRADING_USER" sh -c "ls '$KACO_DATASET_CACHE' >/dev/null 2>&1"; then
    echo "FAIL: $KACO_GRADING_USER can list $KACO_DATASET_CACHE (label leak!)"; exit 1
  fi
  log "OK: dataset cache 0700, unreadable by $KACO_GRADING_USER"
  if [ -d "$KACO_DATASET_CACHE" ] && sudo -u "$KACO_HUMANEVAL_EXECUTOR_USER" sh -c "ls '$KACO_DATASET_CACHE' >/dev/null 2>&1"; then
    echo "FAIL: $KACO_HUMANEVAL_EXECUTOR_USER can list $KACO_DATASET_CACHE (label leak!)"; exit 1
  fi
  log "OK: dataset cache 0700, unreadable by $KACO_HUMANEVAL_EXECUTOR_USER"
  # AGENT UID: the runtime is the single official interpreter; the agent's self-check and the
  # grader both run it. The agent user must execute it, must not modify it, and must not read the
  # answer checkout or the private assets.
  log "verify: agent UID ($KACO_AGENT_USER) executes but cannot modify the runtime..."
  if ! sudo -u "$KACO_AGENT_USER" test -x "$KACO_RUNTIME_DIR/.venv/bin/python3"; then
    echo "FAIL: agent UID $KACO_AGENT_USER cannot execute the runtime python (needed for self-check parity)"; exit 1
  fi
  if sudo -u "$KACO_AGENT_USER" sh -c "test -w '$KACO_RUNTIME_DIR' || test -w '$KACO_RUNTIME_DIR/.venv/bin/python3'"; then
    echo "FAIL: agent UID $KACO_AGENT_USER can WRITE the runtime (must be read-only to preserve the trust boundary)"; exit 1
  fi
  log "OK: agent UID executes the runtime python, cannot modify it"
  log "verify: no low-privilege user can read the answer tree or the private assets..."
  local user path
  for user in "$KACO_AGENT_USER" "$KACO_GRADING_USER" "$KACO_HUMANEVAL_EXECUTOR_USER"; do
    for path in "$REPO_ROOT/cases" "$KACO_ASSET_ROOT/datasets" "$KACO_ASSET_ROOT/materialized_l2"; do
      if [ -e "$path" ] && sudo -u "$user" sh -c "ls '$path' >/dev/null 2>&1"; then
        echo "FAIL: $user can list $path (answer leak!)"; exit 1
      fi
    done
  done
  log "OK: answer tree, datasets and grader L2 inputs unreadable by $KACO_AGENT_USER, $KACO_GRADING_USER and $KACO_HUMANEVAL_EXECUTOR_USER"
}

main() {
  [ "$(uname -s)" = "Linux" ] || { echo "containment setup is Linux-only"; exit 1; }
  # KACO_BASE must live OUTSIDE the answer repo (it holds the world-readable runtime + shared caches;
  # putting it inside the 0700 repo would either expose the repo or hide the runtime from the grading
  # UID). Default is a sibling of the checkout; a custom KACO_BASE inside the repo is refused.
  local _base_abs; _base_abs="$(mkdir -p "$KACO_BASE" && cd "$KACO_BASE" && pwd -P)"
  case "$_base_abs/" in
    "$REPO_ROOT"/*) echo "refusing: KACO_BASE ($_base_abs) must be OUTSIDE the repo ($REPO_ROOT); set KACO_BASE to an external path"; exit 1 ;;
  esac
  log "base=$KACO_BASE  agent_user=$KACO_AGENT_USER  grading slots=$KACO_GRADING_SLOTS (${KACO_GRADING_USER_BASE}N, ${KACO_HUMANEVAL_EXECUTOR_USER_BASE}N)"
  log "runtime=$KACO_RUNTIME_DIR  checkout=$KACO_GRADING_CHECKOUT  assets=$KACO_ASSET_ROOT"
  install_nsjail
  create_grading_user
  build_runtime
  prepare_asset_permissions
  prepare_checkout
  lock_answer_trees
  verify
  # Persist the RESOLVED paths into the live repo's gitignored .kaco/local.json, so the harness /
  # grading entry points pick them up with NO export needed (an explicit KACO_* env still wins).
  # Values are passed as ARGV (never interpolated into the Python source), and the heredoc is QUOTED
  # ('PYEOF') so the shell does no expansion inside it — a path with quotes/spaces/$ can't break the
  # script or inject code. Writing the config is required; if it fails the box needs manual export, so
  # fail loud.
  "$KACO_RUNTIME_DIR/.venv/bin/python3" - \
      "$REPO_ROOT" "$NSJAIL_BIN" "$KACO_GRADING_USER_BASE" "$KACO_HUMANEVAL_EXECUTOR_USER_BASE" "$KACO_RUNTIME_DIR" \
      "$KACO_GRADING_CHECKOUT" "$KACO_CHECKPOINT_CACHE" "$KACO_DATASET_CACHE" "$KACO_GRADING_SLOTS" \
      <<'PYEOF' || { echo "FAIL: could not write .kaco/local.json"; exit 1; }
import sys
from kacobench.local_config import write_local_config
repo, nsjail, user, humaneval_user, runtime, checkout, ckpt, dset, slots = sys.argv[1:10]
write_local_config(repo, {
    "nsjail_bin": nsjail,
    "grading_user": user,
    "humaneval_executor_user": humaneval_user,
    "runtime_dir": runtime,
    "grading_checkout": checkout,
    "checkpoint_cache": ckpt,
    "dataset_cache": dset,
    "grading_slots": int(slots),
})
print("[setup] wrote", repo + "/.kaco/local.json")
PYEOF
  cat <<EOF

[setup] DONE. The resolved config was written to $REPO_ROOT/.kaco/local.json — no export needed.
The runtime at $KACO_RUNTIME_DIR/.venv is the SINGLE official Python: the nsjail grader AND the
agent's self-check both run in it, so a tool installed there once is seen by both. Install custom
tools (e.g. TileLang, CuTe DSL) into that venv; do not maintain a second environment.
Contained grading is used by \`kaco suite\` and \`kaco grade --contained\`; see
docs/tutorial.md#isolation-boundaries.
(An explicit KACO_* env var still overrides the file, e.g. for a one-off on another checkout.)
EOF
}

main "$@"
