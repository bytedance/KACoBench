# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""kacobench.evaluation.grading.containment.grade_contained — the parent-side contained-grade wrapper (same-process).

Runs the FULL ``kacobench/evaluation/grading/run_case.py`` scoring (baseline + candidate, SAME process, identical
to the non-contained path) inside ONE low-privilege grading subprocess, and returns the parsed
result row. The trusted parent only:

  1. stages a per-case scoring dir containing ONLY the current case's projection + the submission
     (NOT the repo, NOT other cases, NOT .git) — :func:`build_scoring_dir`;
  2. launches the subprocess (nsjail + grading UID when attestable; run-as-self in dev) via
     :func:`kacobench.sandbox.staging.worker_argv`, pointed at that dir, under a total wall-clock
     deadline;
  3. reaps any leftover grading-UID process (:func:`staging.kill_grading_user_procs`);
  4. reads + CLASSIFIES the result.

Because baseline + candidate run in the same subprocess, their timing conditions are identical —
there is no cross-process input transport to bias the candidate latency. Isolation is by PERMISSION: the answer trees are 0700 and unreadable by
the grading UID; the subprocess sees only the staged per-case dir. The subprocess MAY read the
CURRENT case's answers (it needs them to grade) — matching an in-process verifier.

RESULT CLASSIFICATION (three distinct outcomes — never collapsed to "candidate failed"):
  * a parseable result row  -> return it verbatim (the candidate verdict — passed / quality_failed /
    cheat_suspected / failed — is run_case's to decide; the CLI exit code ``0 if passed else 1`` is a
    NORMAL signal, not a failure indicator);
  * no row + ``BrokenBaseline`` in stderr -> the reference could not run = a BROKEN CASE (author
    bug), NOT a candidate failure -> raise :class:`BrokenBaselineInSubprocess` (the caller treats it
    like the in-process ``BrokenBaseline`` escaping run_case: run_suite marks a ``broken`` row);
  * no row + a launch / preflight / deadline / reap / transport failure -> :class:`InfraError`
    (a broken RUN, not a candidate verdict) -> the caller fails loud, does not score it.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from kacobench.sandbox import staging as S

# Files a case FOLDER may legitimately carry that the subprocess needs to grade THIS case. The
# baseline (torch_ref) + input builder are resolved centrally from meta.json via kacobench.dispatch
# dispatch, so an L1/L2 case dir is essentially meta.json; real_slice cases also ship the committed
# fingerprint + the locally-materialized weight. NOTHING else from the repo is copied.
_CASE_FILES = ("meta.json", "card.md", "fingerprint.json", "input.pt")

# The dedicated exit code the inner run_case CLI uses to signal a BrokenBaseline (a broken CASE,
# distinct from a candidate verdict). MUST match kacobench/evaluation/grading/run_case.py::EXIT_BROKEN_BASELINE. Kept as a
# small independent constant so this package has no import dependency on the formal graders.
_EXIT_BROKEN_BASELINE = 3


class InfraError(RuntimeError):
    """A containment / environment failure (launch, preflight, deadline, reap, unparseable output
    with no BrokenBaseline signal). NOT a candidate verdict — the caller must fail loud, not score."""


class BrokenBaselineInSubprocess(RuntimeError):
    """The subprocess raised ``BrokenBaseline`` (the reference/oracle could not run — an author bug),
    surfaced across the process boundary. Mirrors the in-process ``BrokenBaseline`` escaping run_case:
    a BROKEN CASE, never a candidate failure."""


def build_scoring_dir(
    case_dir: str,
    submission_path: str,
    *,
    parent_dir: str | None = None,
) -> str:
    """Create a per-case scoring dir containing ONLY the current case's projection + the submission.

    Layout (all maintainer-owned; grading-UID readable/traversable, never writable except grade.json):
        <tmp>/case/<meta.json + card.md + real_slice's fingerprint.json/input.pt>
        <tmp>/submission.py     (O_NOFOLLOW, regular-file-only copy — reuses stage_submission's safety)
        <tmp>/assets/materialized_l2/  (L2 only: the current case's grader packages)
        <tmp>/                  (grade.json is written here by the subprocess)

    Returns the temp dir path. The caller is responsible for removing it. The repo, other cases and
    .git are NEVER copied — the subprocess is pointed only at ``<tmp>/case``."""
    tmp = tempfile.mkdtemp(prefix="kaco_grade_", dir=parent_dir)
    case_out = os.path.join(tmp, "case")
    os.makedirs(case_out, exist_ok=True)
    src = Path(case_dir)
    if not (src / "meta.json").is_file():
        shutil.rmtree(tmp, ignore_errors=True)
        raise InfraError(
            f"case dir {case_dir!r} has no meta.json — cannot project a scoring dir"
        )
    for name in _CASE_FILES:
        f = src / name
        if f.is_file():
            shutil.copyfile(
                f, os.path.join(case_out, name)
            )  # regular-file copy; no dir/symlink follow into repo
    # Stage the submission with the SAME symlink-safe, regular-file-only guarantee
    # (reuses stage_submission: O_NOFOLLOW source, copy through the fd, 0644 result). It writes
    # ``submission.py`` into the dir we pass.
    S.stage_submission(
        submission_path, tmp, ""
    )  # grading_user unused by stage_submission's copy
    _project_l2_packages(src, case_out, tmp)
    # Everything the grading UID must reach (the tmp dir + its ancestors) traversable.
    os.chmod(tmp, 0o755)
    os.chmod(case_out, 0o755)
    S.ensure_traversable(tmp)
    return tmp


def _project_l2_packages(case_src: Path, case_out: str, tmp: str) -> None:
    """Expose ONLY the current L2 case's grader packages at ``<tmp>/assets/materialized_l2``.

    The grader resolves packages from the ``assets/`` directory above the case folder
    (kacobench.inputs.l2.materialized_l2.grader_panel_root), so the projected case finds exactly
    these. The source is the maintainer's panel root above the original case folder, which the
    grading UID cannot read. Files are hard-linked when possible (same filesystem, world-readable
    source) and copied otherwise. No-op for non-L2 cases."""
    from kacobench.inputs.l2.materialized_l2 import grader_panel_root

    meta = json.loads(Path(case_out, "meta.json").read_text())
    if str(meta.get("level") or "").lower() != "l2":
        return
    declarations = (meta.get("formal_input_panel") or {}).get("source_packages") or []
    source_root = grader_panel_root(case_src)
    target_root = Path(tmp, "assets", "materialized_l2")
    target_root.mkdir(parents=True, exist_ok=True)

    def link_or_copy(src: str, dst: str) -> None:
        if os.stat(src).st_mode & 0o004:
            try:
                os.link(src, dst)
                return
            except OSError:
                pass
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o644)

    for declaration in declarations:
        package_id = declaration.get("asset_package") or declaration.get("package_id")
        if not isinstance(package_id, str) or not package_id:
            continue  # the grader rejects a malformed declaration itself
        package = source_root / package_id
        if package.is_dir():
            shutil.copytree(
                package.resolve(), target_root / package_id, copy_function=link_or_copy
            )
    for directory in (target_root.parent, target_root, *target_root.iterdir()):
        os.chmod(directory, 0o755)


def _case_runtime_python(cfg: S.ContainmentConfig, case_dir: str) -> str:
    """The interpreter for the case in ``case_dir``; see :func:`case_interpreter`."""
    return case_interpreter(cfg, _read_case_meta_or_infra(case_dir))


def case_interpreter(cfg: S.ContainmentConfig, meta: dict) -> str:
    """The interpreter for a case (main or compatibility environment).

    Official mode resolves it below the configured runtime and fails loud if absent. Dev-degrade
    uses the same environment layout below the current install root, falling back to the
    current interpreter when that environment is not installed.
    """
    if not cfg.runtime_dir:
        from kacobench import runtime_env

        candidate = runtime_env.case_python(meta, runtime_env.install_root())
        return os.fspath(candidate) if candidate.is_file() else sys.executable
    py = S.resolve_runtime_python(cfg.runtime_dir, meta)
    if not py:
        raise InfraError(
            f"the official runtime has no usable interpreter for this case under {cfg.runtime_dir!r}; "
            "rebuild it with kaco-containment-setup.sh"
        )
    return py


def _run_case_argv(
    cfg: S.ContainmentConfig,
    tmp: str,
    *,
    submission_path: str,
    device: str,
    extra: list[str],
) -> list[str]:
    """The inner command: the real run_case CLI, pointed at the staged dir, emitting JSON. The
    subprocess writes the row to stdout (--json); the parent captures it. Uses the runtime python when
    a runtime_dir is configured (attestable), else the case's interpreter in the current install."""
    py = _case_runtime_python(cfg, os.path.join(tmp, "case"))
    argv = [
        py,
        "-m",
        "kacobench.evaluation.grading.run_case",
        "--case",
        os.path.join(tmp, "case"),
        "--submission",
        submission_path,
        "--device",
        device,
        "--json",
    ]
    argv += extra
    return argv


def _read_case_meta_or_infra(case_dir: str) -> dict:
    """Read a case's meta.json, FAIL-LOUD as InfraError on any read/parse error. Used by the L3
    classification: a meta we cannot read must NOT silently fall through to the shared-process label-projecting
    path (which would expose labels) — it is a broken run."""
    try:
        return json.loads(Path(case_dir, "meta.json").read_text())
    except (OSError, ValueError) as exc:
        raise InfraError(
            f"cannot read case meta {case_dir!r} to classify L3 isolation: {exc}"
        ) from exc


def _is_l3_task_accuracy(meta: dict) -> bool:
    """A real-checkpoint task_accuracy (L3) case — the family whose labels label isolation protects."""
    return (
        meta.get("input_kind") == "real_checkpoint"
        and meta.get("quality_mode") == "task_accuracy"
    )


def _isolated_l3_family_supported(meta: dict) -> bool:
    """True iff this L3 task_accuracy case's family has a wired LABEL-ISOLATED accuracy driver. Mirrors
    the driver's own guard (l3_grader._run_case_task_accuracy checks the SAME
    ``_ISO_SUPPORTED_FAMILIES``), so this supervisor pre-check admits exactly the families the driver
    accepts — no broader (would route an unwired family into a driver that then can't reduce it) and no
    narrower (would refuse a wired family here). The DECODE-phase fail-closed
    is enforced INSIDE the driver (phase != prefill -> IsolatedUnsupported), not here — a supported
    family with a decode phase still reaches the driver and is refused there, surfaced as the expected
    fail-closed boundary. FAIL-LOUD (InfraError) if family routing / the isolated registry cannot be
    resolved — never swallow the error and fall back to the shared-process label-projecting path."""
    try:
        from kacobench.operators import route_task_family
        from kacobench.evaluation.grading.l3_isolated import _ISO_SUPPORTED_FAMILIES

        return route_task_family(meta) in _ISO_SUPPORTED_FAMILIES
    except Exception as exc:
        raise InfraError(
            f"cannot resolve the L3 family for isolation routing (refusing to fall back to the "
            f"label-projecting path): {exc!r}"
        ) from exc


def _prep_timeout_from_extra(extra: list[str] | None, level: str) -> float | None:
    """Recover the candidate-prep budget the caller pinned into the inner argv (grade_context appends
    ``--candidate-prep-timeout N``; 0 = disabled). Returns the seconds, or None if disabled. Falls back
    to the resolved per-level default when the flag is absent."""
    args = list(extra or [])
    for i, a in enumerate(args):
        if a == "--candidate-prep-timeout" and i + 1 < len(args):
            try:
                value = float(args[i + 1])
            except ValueError:
                break
            return value if value > 0 else None
    from kacobench.evaluation.grade_common import resolve_prep_timeout_s

    return resolve_prep_timeout_s(level, cli_override_s=None, disabled=False)


def _parse_l3_overrides(extra: list[str] | None) -> dict:
    """Recover the passthrough L3 knobs the caller encoded in the inner argv (ContainmentContext.
    overrides_to_argv) into ``grade_task_accuracy_isolated`` kwargs. Only the flags relevant to the L3
    task_accuracy path are read; L1/L2 flags are ignored here."""
    args = list(extra or [])
    out: dict = {}

    def _val(flag):
        if flag in args:
            i = args.index(flag)
            if i + 1 < len(args):
                return args[i + 1]
        return None

    if "--ablation-quality" in args:
        i = args.index("--ablation-quality")
        if i + 1 < len(args) and args[i + 1] == "strict":
            out["metric_error_threshold"] = 0.0
    l3_constraint = _val("--l3-quality-constraint")
    if l3_constraint is not None:
        try:
            out["metric_error_threshold"] = float(l3_constraint)
        except ValueError:
            pass  # run_case's own argument parsing has already validated it
    for flag, key, cast in (
        ("--n-warmup", "n_warmup", int),
        ("--n-repeat", "n_repeat", int),
    ):
        v = _val(flag)
        if v is not None:
            try:
                out[key] = cast(v)
            except ValueError:
                pass
    return out


def _grade_l3_isolated_subprocess(
    cfg: S.ContainmentConfig,
    case_dir: str,
    submission_path: str,
    *,
    repo: str,
    device: str,
    deadline_s: float,
    checkpoint_cache_dir: str | None,
    offline: bool,
    prep_timeout_s: float | None,
    overrides: dict,
    parent_dir: str | None,
) -> dict:
    """Run the label-isolated L3 grade in a MAINTAINER-UID EVALUATOR SUBPROCESS under a HARD wall-clock.
    The evaluator (labels + baseline + scoring) + its kacograder worker child are
    both descendants of THIS process; we ``wait(timeout=deadline_s)`` and, on timeout, ``killpg(SIGKILL)``
    the evaluator's session group — a real hard kill that unwinds a baseline wedged in a CUDA C++ call
    (which ``interrupt_main`` cannot). The evaluator writes a structured result file we classify:
      * kind=="row"              -> return the verdict row;
      * kind=="broken_baseline"  -> BrokenBaselineInSubprocess (author bug);
      * kind=="infra"            -> InfraError;
      * timeout / no result      -> InfraError.
    Uses the SAME runtime python the worker uses (attestable) so the evaluator imports the official
    kacobench; dev-degrade uses the current interpreter."""
    import tempfile as _tempfile

    work = _tempfile.mkdtemp(prefix="kaco_l3sup_", dir=parent_dir)
    # OUTERMOST cleanup starts HERE — right after mkdtemp — so a failure in chmod / writing job.json also
    # removes ``work`` (no kaco_l3sup_* residue). 0711: the kacograder worker only needs to TRAVERSE into
    # its own staging subdir created inside ``work``; it must NOT be able to LIST or read the supervisor's
    # private files (job.json carries maintainer paths: original case/submission/repo).
    try:
        os.chmod(work, 0o711)
        job = {
            "cfg": {
                "grading_user": cfg.grading_user,
                "runtime_dir": cfg.runtime_dir,
                "python": cfg.python,
                "humaneval_executor_user": cfg.humaneval_executor_user,
                "nsjail_bin": cfg.nsjail_bin,
                "time_limit_s": int(cfg.time_limit_s),
            },
            "case_dir": str(case_dir),
            "submission_path": str(submission_path),
            "repo": str(repo),
            "device": device,
            "deadline_s": float(deadline_s),
            "checkpoint_cache_dir": checkpoint_cache_dir,
            "offline": bool(offline),
            # Stage the worker cwd INSIDE our ``work`` dir so the supervisor's leak-proof rmtree(work)
            # below also removes it — even if we SIGKILL the evaluator subprocess on a hard-timeout, so its
            # own finally: rmtree(worker_cwd) never runs. This is the fix for a leaked kaco_l3iso_* dir.
            "prep_timeout_s": prep_timeout_s,
            "overrides": overrides or {},
            "parent_dir": work,
        }
        job_path = os.path.join(work, "job.json")
        result_path = os.path.join(work, "result.json")
        # Private supervisor files: 0600, maintainer-only. The evaluator subprocess (maintainer UID) reads
        # job.json + writes result/stdout/stderr; the kacograder worker never needs them and (0711 dir +
        # 0600 files) cannot read them even by guessing the name.
        fd = os.open(job_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(job, f)
        # PRE-CREATE result.json 0600 too: the evaluator writes it with a plain open("w") which would
        # otherwise create it 0644. Pre-creating it 0600 means the evaluator's later truncate-write keeps
        # the private mode (open of an existing file does not reset perms). Close immediately; the
        # evaluator (maintainer UID) reopens it to write the verdict.
        os.close(os.open(result_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600))

        py = _case_runtime_python(cfg, case_dir)
        argv = [
            py,
            "-m",
            "kacobench.evaluation.grading.containment.l3_evaluator_main",
            "--job",
            job_path,
            "--result",
            result_path,
        ]
        # The evaluator runs as the MAINTAINER (this UID) — NOT jailed; only its candidate-worker
        # grandchild is kacograder. start_new_session makes it a session leader so we can SIGKILL the group.
        env = dict(os.environ)
        if checkpoint_cache_dir:
            env["KACO_CHECKPOINT_CACHE"] = str(checkpoint_cache_dir)
        env["KACO_REPO"] = repo
        if not cfg.runtime_dir:
            env["PYTHONPATH"] = os.pathsep.join(
                filter(None, [repo, env.get("PYTHONPATH", "")])
            )
        out_path = os.path.join(work, "stdout.txt")
        err_path = os.path.join(work, "stderr.txt")
        timed_out = False
        proc = None
        try:
            try:
                # 0600 stdout/stderr — candidate stderr context stays maintainer-only.
                fout = os.fdopen(
                    os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600),
                    "wb",
                )
                ferr = os.fdopen(
                    os.open(err_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600),
                    "wb",
                )
            except OSError as exc:
                raise InfraError(
                    f"could not open evaluator output files: {exc}"
                ) from exc
            try:
                try:
                    proc = subprocess.Popen(
                        argv,
                        stdout=fout,
                        stderr=ferr,
                        stdin=subprocess.DEVNULL,
                        env=env,
                        start_new_session=True,
                    )
                except (FileNotFoundError, PermissionError) as exc:
                    raise InfraError(
                        f"could not launch L3 evaluator subprocess {argv[0]!r}: {exc}"
                    ) from exc
                try:
                    rc = proc.wait(timeout=deadline_s)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    _kill_group(
                        proc
                    )  # HARD kill: evaluator + kacograder worker grandchild
                    try:
                        rc = proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        rc = -1
            finally:
                fout.close()
                ferr.close()
            if timed_out:
                raise InfraError(
                    f"L3 isolated evaluator exceeded the total wall-clock deadline "
                    f"({deadline_s}s) — evaluator/baseline or candidate worker wedged; "
                    "SIGKILLed the evaluator session group"
                )
        finally:
            # Reap any grading-UID escapee (attestable) after the hard kill.
            if cfg.attestable:
                leftover = S.kill_grading_user_procs(cfg.grading_user)
                if leftover:
                    raise InfraError(
                        f"{leftover} grading-UID process(es) survived teardown (escapee)"
                    )

        result = _read_result(result_path)
        err_tail = "\n".join((_read_text(err_path) or "").strip().splitlines()[-40:])
        if not isinstance(result, dict) or "kind" not in result:
            raise InfraError(
                f"L3 evaluator produced no structured result (exit {rc}); stderr tail:\n{err_tail}"
            )
        kind = result["kind"]
        if kind == "broken_baseline":
            raise BrokenBaselineInSubprocess(f"{result.get('error', '')}\n{err_tail}")
        if kind == "infra":
            raise InfraError(f"{result.get('error', '')}\n{err_tail}")
        if kind == "row" and isinstance(result.get("row"), dict):
            return result["row"]
        raise InfraError(
            f"L3 evaluator returned an unrecognized result kind {kind!r}; stderr tail:\n{err_tail}"
        )
    finally:
        S.remove_job_dir(work, cfg)  # ALWAYS clean the supervisor dir


def grade_contained(
    cfg: S.ContainmentConfig,
    case_dir: str,
    submission_path: str,
    *,
    repo: str,
    device: str = "cpu",
    deadline_s: float = 900.0,
    preflight_result: S.PreflightResult | None = None,
    extra_run_case_args: list[str] | None = None,
    parent_dir: str | None = None,
    checkpoint_cache_dir: str | None = None,
    offline: bool = False,
) -> dict:
    """Grade ONE submission against ONE case inside a low-privilege subprocess; return the row.

    Attested grades hold the host-wide grading-user lock (:func:`staging.grading_user_lock`); see
    :func:`_grade_contained_locked` for the grading contract.
    """
    created_parent = None
    if parent_dir is None:
        # Job dirs go next to the submission; remove this holder again when the grade leaves it empty.
        created_parent = Path(submission_path).resolve().parent / ".tmp"
        created_parent.mkdir(exist_ok=True)
        parent_dir = str(created_parent)
    try:
        with S.grading_user_lock(cfg):
            return _grade_contained_locked(
                cfg,
                case_dir,
                submission_path,
                repo=repo,
                device=device,
                deadline_s=deadline_s,
                preflight_result=preflight_result,
                extra_run_case_args=extra_run_case_args,
                parent_dir=parent_dir,
                checkpoint_cache_dir=checkpoint_cache_dir,
                offline=offline,
            )
    finally:
        if created_parent is not None:
            try:
                created_parent.rmdir()
            except OSError:
                pass  # other jobs still use it


def _grade_contained_locked(
    cfg: S.ContainmentConfig,
    case_dir: str,
    submission_path: str,
    *,
    repo: str,
    device: str = "cpu",
    deadline_s: float = 900.0,
    preflight_result: S.PreflightResult | None = None,
    extra_run_case_args: list[str] | None = None,
    parent_dir: str | None = None,
    checkpoint_cache_dir: str | None = None,
    offline: bool = False,
) -> dict:
    """Grade ONE submission against ONE case inside a low-privilege subprocess; return the row.

    ``repo`` is the trusted repo root (holds kacobench/evaluation/grading/run_case.py + the case dir). ``preflight_result``
    (attestable mode) MUST be the startup-verified preflight with non-empty answer_roots — this
    function does not fabricate one. Raises :class:`InfraError` on containment/environment failure and
    :class:`BrokenBaselineInSubprocess` on a broken case; otherwise returns the parsed run_case row
    (with a ``containment`` field stamped).

    L3 (real-checkpoint) cases go to the label-isolated evaluator subprocess, which receives
    ``checkpoint_cache_dir`` (the maintainer's external, world-readable public-weights cache) as
    ``KACO_CHECKPOINT_CACHE``. ``offline`` adds ``--offline`` + ``HF_HUB_OFFLINE=1``/
    ``TRANSFORMERS_OFFLINE=1`` so a missing cache fails loud (infra) instead of a silent download."""
    if cfg.attestable:
        if preflight_result is None:
            raise InfraError(
                "attestable mode requires a startup preflight_result (non-empty "
                "answer_roots); refusing to grade without verified answer isolation"
            )
        # BOTH ok AND attestable must hold — ``ok`` alone can be True in dev-degrade (the preflight
        # reports "not attestable, but ok"); an attestable grade must have verified real isolation.
        if not (preflight_result.ok and preflight_result.attestable):
            raise InfraError(
                "preflight is not ok+attestable: "
                + "; ".join(preflight_result.problems)
            )

    # --- LABEL-ISOLATED L3 topology (scoring integrity) ----------------------------------------------
    # EVERY L3 task_accuracy case is intercepted here BEFORE the shared-process path (which
    # projects the label-bearing dataset cache into a worker-readable dir, exposing labels). The
    # decision is three-way and fail-CLOSED:
    #   * NOT an L3 task_accuracy case         -> fall through to the L1/L2 contained path.
    #   * L3 task_accuracy + isolated driver   -> grade_task_accuracy_isolated (labels stay evaluator-side).
    #   * L3 task_accuracy, NO isolated driver -> InfraError. NEVER the shared-process path (would leak labels).
    # A meta we cannot read, or a family we cannot route, is InfraError too (fail-loud, never a silent
    # fall-back).
    meta = _read_case_meta_or_infra(case_dir)
    if meta.get("runner") == "octo_action_fidelity_reference":
        # Octo's evaluator already keeps labels and references in this (maintainer) process and
        # runs only the candidate's JAX worker under the grading user; give it this containment.
        from kacobench.caseio import load_case
        from kacobench.evaluation.grading.l3_grader import _run_case_octo_external

        overrides = _parse_l3_overrides(extra_run_case_args)
        if {"--n-warmup", "--n-repeat"} & set(extra_run_case_args or []):
            print(
                "note: the Octo case times its fixed evaluation panel; "
                "--n-warmup/--n-repeat are ignored",
                file=sys.stderr,
            )
        row = _run_case_octo_external(
            load_case(case_dir),
            submission_path,
            device=device,
            prep_timeout_s=_prep_timeout_from_extra(extra_run_case_args, "l3"),
            metric_error_threshold=overrides.get("metric_error_threshold"),
            containment=cfg,
        )
        row["containment"] = "attested" if cfg.attestable else "dev-degraded"
        return row
    if _is_l3_task_accuracy(meta):
        if _isolated_l3_family_supported(meta):
            from kacobench.caseio import load_case

            case = load_case(case_dir)
            prep_s = _prep_timeout_from_extra(
                extra_run_case_args, str(case.meta.get("level", ""))
            )
            overrides = _parse_l3_overrides(extra_run_case_args)
            # HARD wall-clock: run the trusted evaluator in a maintainer-UID SUBPROCESS
            # under wait(timeout) + killpg(SIGKILL). A Python watchdog could not unwind a baseline wedged
            # in a CUDA C++ call; only the process boundary is a real hard kill. The evaluator subprocess
            # is its own session leader, so SIGKILLing its group also kills the kacograder worker.
            row = _grade_l3_isolated_subprocess(
                cfg,
                case_dir,
                submission_path,
                repo=repo,
                device=device,
                deadline_s=deadline_s,
                checkpoint_cache_dir=checkpoint_cache_dir,
                offline=offline,
                prep_timeout_s=prep_s,
                overrides=overrides,
                parent_dir=parent_dir,
            )
            args = list(extra_run_case_args or [])
            if "--ablation-quality" in args:
                index = args.index("--ablation-quality")
                if index + 1 < len(args):
                    row["ablation_quality"] = args[index + 1]
            return row
        else:
            from kacobench.operators import route_task_family

            raise InfraError(
                f"L3 task_accuracy family {route_task_family(meta)!r} has no label-isolated driver yet; "
                "refusing to grade it via the shared-process path (which would project the "
                "scored labels into a candidate-readable dir). Wire the isolated driver first."
            )

    submission_is_bundle = os.path.isdir(submission_path)
    tmp = build_scoring_dir(case_dir, submission_path, parent_dir=parent_dir)
    staged_submission = (
        os.path.join(tmp, "submission", "solution.py")
        if submission_is_bundle
        else os.path.join(tmp, "submission.py")
    )
    # The inner run_case (running as the grading UID under nsjail) must be able to CREATE the result
    # file, but the scoring dir itself is 0755 maintainer-owned (UID-readable, not UID-writable). Give
    # it a dedicated UID-WRITABLE subdir for the one result file. This is the ONLY UID-writable path in
    # the job and holds no answer material (just the row the grader itself produced). stdout/stderr go
    # to parent-opened files, so this is the sole thing the child creates.
    result_dir = os.path.join(tmp, "result")
    os.makedirs(result_dir, exist_ok=True)
    os.chmod(
        result_dir, 0o777
    )  # ephemeral per-job dir; UID must be able to write grade.json here
    result_path = os.path.join(
        result_dir, "grade.json"
    )  # inner run_case writes the row HERE (not stdout)
    extra = list(extra_run_case_args or [])
    if offline and "--offline" not in extra:
        extra.append(
            "--offline"
        )  # forbid all HF fetches; missing cache -> fail loud (infra)
    # --result-file points the inner run_case at the dedicated result file, so candidate stdout
    # noise can never be mistaken for the row.
    extra += ["--result-file", result_path]
    inner = _run_case_argv(
        cfg,
        tmp,
        submission_path=staged_submission,
        device=device,
        extra=extra,
    )
    # sudo scrubs the environment before nsjail, so the jailed process receives only what is passed
    # explicitly via nsjail --env (worker_argv's jail_env). No recursion guard is needed: the inner
    # command has no --contained flag, so the inner process never re-dispatches.
    jail_env = {
        # The grading user has no home directory; keep library caches and temporary files inside
        # the job dir (the system /tmp is shared with the agent).
        **S.private_tmp_env(os.path.join(tmp, "result", "tmp")),
        "HOME": os.path.join(tmp, "result"),
        "HF_HOME": os.path.join(tmp, "result", "huggingface"),
        "XDG_CACHE_HOME": os.path.join(tmp, "result", "cache"),
    }
    # Pin the SINGLE official runtime for the jailed grade too, IDENTICALLY to the agent's self-check
    # (kaco_run_agent uses the same staging.runtime_env_overlay). This matters beyond the
    # top-level python: if the submission itself runs `subprocess.run(["python"/"nvcc"/tilelang, ...])`,
    # PATH/VIRTUAL_ENV/PYTHONNOUSERSITE must resolve the SAME toolchain the agent saw in self-check,
    # else a TileLang / CUDA-extension / CuTe-DSL solution could self-check green and grade differently.
    # Empty in dev-degrade / no-runtime (the overlay returns {}). nsjail forwards these via --env
    # (worker_argv merges jail_env over the base PATH), and the dev-degrade branch env.update below
    # applies them to the direct child too.
    jail_env.update(S.runtime_env_overlay(cfg.runtime_dir, meta=meta))
    if not cfg.runtime_dir:
        jail_env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [repo, os.environ.get("PYTHONPATH", "")])
        )
    # Offline forces HF's own offline switches too, so no code path can reach the network.
    if offline:
        jail_env["HF_HUB_OFFLINE"] = "1"
        jail_env["TRANSFORMERS_OFFLINE"] = "1"
    argv = S.worker_argv(cfg, inner_argv=inner, cwd=tmp, jail_env=jail_env)
    # In dev-degrade (no nsjail) the child inherits this env directly.
    env = dict(os.environ)
    env.update(jail_env)

    exclude = set()
    proc = None
    # Redirect the subprocess's stdout/stderr to FILES, not PIPEs, and wait on the PROCESS (not a pipe
    # EOF). A candidate may spawn a detached child (setsid) that INHERITS the stdout fd; with a pipe,
    # communicate() would block until that child dies (holding the write end open) even after run_case
    # itself exited. Files + proc.wait(timeout) key the deadline to run_case's own exit, and a leftover
    # child can't stall us — it is caught by the grading-UID reap below.
    out_path = os.path.join(tmp, "stdout.txt")
    err_path = os.path.join(tmp, "stderr.txt")
    timed_out = False
    try:
        try:
            fout = open(out_path, "wb")
            ferr = open(err_path, "wb")
        except OSError as exc:
            raise InfraError(f"could not open subprocess output files: {exc}") from exc
        try:
            try:
                proc = subprocess.Popen(
                    argv,
                    stdout=fout,
                    stderr=ferr,
                    stdin=subprocess.DEVNULL,
                    cwd=(None if cfg.attestable else tmp),
                    env=env,
                    start_new_session=True,
                )
            except (FileNotFoundError, PermissionError) as exc:
                raise InfraError(
                    f"could not launch grading subprocess {argv[0]!r}: {exc}"
                ) from exc
            try:
                rc = proc.wait(
                    timeout=deadline_s
                )  # waits on run_case's OWN exit, not pipe EOF
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_group(proc)
                try:
                    rc = proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    rc = -1
        finally:
            fout.close()
            ferr.close()
        if timed_out:
            raise InfraError(
                f"grading subprocess exceeded deadline ({deadline_s}s) — candidate wedged"
            )
    finally:
        # Reap any grading-UID escapee (setsid/background) after the job (serial GPU => none should
        # remain). Only meaningful in attestable mode (a real dedicated UID); dev runs as self.
        if cfg.attestable:
            try:
                leftover = S.kill_grading_user_procs(
                    cfg.grading_user, exclude_pids=exclude
                )
            except Exception as exc:  # a sweep that itself raised is a cleanup failure
                S.remove_job_dir(tmp, cfg)
                raise InfraError(f"grading-UID process sweep raised: {exc!r}") from exc
            if leftover:
                S.remove_job_dir(tmp, cfg)
                raise InfraError(
                    f"{leftover} grading-UID process(es) survived teardown (escapee)"
                )

    err = _read_text(err_path)
    result = _read_result(result_path)
    S.remove_job_dir(tmp, cfg)

    # Classify by the STRUCTURED result file (the AUTHORITATIVE signal) — never by parsing candidate-
    # polluted stdout, grepping stderr, or trusting the exit code ALONE:
    #   * a broken_baseline marker -> broken CASE (author bug), not candidate-failed. The dedicated
    #     exit code corroborates it but is NOT sufficient on its own: a submission that does
    #     ``raise SystemExit(3)`` at import would otherwise be misreported as an author baseline error,
    #     so we REQUIRE the marker the trusted inner run_case wrote.
    #   * a row dict               -> candidate verdict, returned verbatim (exit 0/1 is normal).
    #   * anything else            -> no trustworthy result -> infra (never a synthesized failed row).
    tail = "\n".join((err or "").strip().splitlines()[-40:])
    if isinstance(result, dict) and result.get("broken_baseline"):
        # (exit code 3 is the expected corroboration, but the marker is what makes it authoritative)
        raise BrokenBaselineInSubprocess(
            f"reference/oracle could not run in the grading subprocess (BrokenBaseline): "
            f"{result.get('error', '')}\n{tail}"
        )
    if isinstance(result, dict) and "status" in result:
        result["containment"] = "attested" if cfg.attestable else "dev-degraded"
        return result
    raise InfraError(
        f"grading subprocess produced no result file (exit {rc}); stderr tail:\n{tail}"
    )


def _read_result(path: str) -> dict | None:
    """Read the STRUCTURED result the inner run_case wrote to the dedicated result file (a row dict,
    or a ``{"broken_baseline": True, ...}`` marker). None if the file is absent (the subprocess died
    before writing one) or unparseable. This is the ONLY source of the verdict — candidate stdout is
    never consulted, so debug prints cannot corrupt the row."""
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _kill_group(proc: subprocess.Popen) -> None:
    """SIGKILL the subprocess's session group (it was started with start_new_session)."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            proc.kill()
        except (ProcessLookupError, PermissionError):
            pass


def _read_text(path: str) -> str:
    try:
        with open(path, "r", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


__all__ = [
    "grade_contained",
    "build_scoring_dir",
    "InfraError",
    "BrokenBaselineInSubprocess",
]
