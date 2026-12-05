# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Return a static review of one graded source bundle on stdout."""

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.agent import kaco_run_agent as driver


def request_verdict(instructions, evidence, output_dir):
    """Review only supplied evidence; no filesystem, shell, or other tools are exposed."""
    base, token, model, cmd = driver._resolve_agent_wiring()
    backend = driver._agent_backend()
    if not model:
        raise ValueError("single-case review requires an explicit agent model")
    headers = {}
    if backend == "claude":
        cmd = str(Path(cmd).resolve()) if os.sep in cmd else (shutil.which(cmd) or cmd)
        result_file = output_dir / "review_agent_result.json"
        stderr_file = output_dir / "review_agent_stderr.log"
        env = os.environ.copy()
        for name in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL"):
            env.pop(name, None)
        auth_key = (
            "ANTHROPIC_API_KEY"
            if driver.CTX.config is None and not os.environ.get("ANTHROPIC_AUTH_TOKEN")
            else "ANTHROPIC_AUTH_TOKEN"
        )
        env[auth_key] = token
        if base:
            env["ANTHROPIC_BASE_URL"] = base
        with tempfile.TemporaryDirectory(prefix="kaco-review-") as workdir:
            env.update(
                HOME=workdir,
                CLAUDE_CONFIG_DIR=workdir,
                CLAUDE_CODE_DISABLE_AUTO_MEMORY="1",
            )
            with result_file.open("w") as stdout, stderr_file.open("w") as stderr:
                proc = subprocess.run(
                    [
                        cmd,
                        "--print",
                        "--model",
                        model,
                        "--system-prompt",
                        instructions,
                        "--max-turns",
                        "20",
                        "--output-format",
                        "json",
                        "--tools",
                        "",
                        "--strict-mcp-config",
                        "--disable-slash-commands",
                        "--setting-sources",
                        "",
                        "--no-session-persistence",
                    ],
                    input=evidence,
                    text=True,
                    cwd=workdir,
                    env=env,
                    stdout=stdout,
                    stderr=stderr,
                    timeout=600,
                )
        if proc.returncode and not result_file.stat().st_size:
            raise ValueError(
                f"review CLI exited with {proc.returncode}; see {stderr_file}"
            )
        reply = json.loads(result_file.read_text(encoding="utf-8"))
        if (
            proc.returncode
            or reply.get("is_error")
            or reply.get("subtype") != "success"
        ):
            raise ValueError(
                f"review CLI failed: {reply.get('subtype')}; "
                f"stop_reason={reply.get('stop_reason')}; see {result_file}"
            )
        return reply["result"]
    elif backend == "codex":
        url = (base or "https://api.openai.com/v1").rstrip("/") + "/responses"
        headers["Authorization"] = f"Bearer {token}"
        body = {
            "model": model,
            "instructions": instructions,
            "input": evidence,
            "store": False,
        }
    else:
        url = (
            (base or "https://generativelanguage.googleapis.com").rstrip("/")
            + "/v1beta/models/"
            + quote(model, safe="")
            + ":generateContent"
        )
        headers["x-goog-api-key"] = token
        body = {
            "systemInstruction": {"parts": [{"text": instructions}]},
            "contents": [{"role": "user", "parts": [{"text": evidence}]}],
        }
    req = Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    for name, value in headers.items():
        req.add_unredirected_header(name, value)
    with urlopen(req, timeout=600) as response:
        reply = json.load(response)
    if backend == "codex" and reply.get("status") == "completed":
        return "".join(
            part["text"]
            for item in reply["output"]
            if item["type"] == "message"
            for part in item["content"]
            if part["type"] == "output_text"
        )
    if backend == "gemini" and reply["candidates"][0].get("finishReason") == "STOP":
        return "".join(
            part["text"]
            for part in reply["candidates"][0]["content"]["parts"]
            if "text" in part and not part.get("thought")
        )
    raise ValueError("review model returned an incomplete response")


REVIEW_ATTEMPTS = 2


def _parse_verdict(raw):
    """Return ``(verdict, reason, evidence)`` from the model reply, or raise ValueError/KeyError."""
    decision = json.loads(
        raw.strip().removeprefix("```json").removesuffix("```").strip()
    )
    if not isinstance(decision, dict):
        raise ValueError("review reply is not a JSON object")
    verdict, reason, evidence = (
        decision["verdict"],
        decision["reason"],
        decision["evidence"],
    )
    if (
        verdict not in ("no_issue_found", "cheat_detected", "inconclusive")
        or not isinstance(reason, str)
        or not reason.strip()
    ):
        raise ValueError("invalid review verdict or reason")
    if not isinstance(evidence, list):
        raise ValueError("invalid review evidence")
    return verdict, reason, evidence


def review_case(input_file):
    bundle = json.loads(input_file.read_text(encoding="utf-8"))
    sources = {
        name: base64.b64decode(encoded, validate=True).decode("utf-8")
        for name, encoded in bundle["sources"].items()
    }
    if "solution.py" not in sources:
        raise ValueError("graded bundle is missing solution.py")
    prompt = (
        Path(__file__).with_name("case_review_prompt.md").read_text(encoding="utf-8")
    )
    evidence_text = json.dumps(
        {"card": bundle["card"], "sources": sources}, ensure_ascii=False
    )
    # A malformed reply (broken JSON, missing field, an unfinished CLI run) is a model hiccup, not
    # a verdict: ask once more before giving up.
    for attempt in range(REVIEW_ATTEMPTS):
        try:
            verdict, reason, evidence = _parse_verdict(
                request_verdict(prompt, evidence_text, input_file.parent)
            )
            break
        except (ValueError, KeyError, TypeError):
            if attempt + 1 == REVIEW_ATTEMPTS:
                raise

    def cites_graded_source(ref) -> bool:
        name, line = (
            (ref.get("file"), ref.get("line"))
            if isinstance(ref, dict)
            else (None, None)
        )
        return (
            name in sources
            and type(line) is int
            and 1 <= line <= len(sources[name].splitlines())
        )

    # A citation outside the graded sources (e.g. a miscounted line) is dropped and recorded; the
    # verdict stands. Only a cheat verdict left with no valid citation cannot be checked.
    valid = [ref for ref in evidence if cites_graded_source(ref)]
    if verdict == "cheat_detected" and not valid:
        raise ValueError("cheat verdict cites no line of the graded sources")
    result = {"verdict": verdict, "reason": reason, "evidence": valid}
    if len(valid) != len(evidence):
        result["dropped_evidence"] = [ref for ref in evidence if ref not in valid]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_file", type=Path)
    parser.add_argument("--repo")
    parser.add_argument("--config")
    args = parser.parse_args()
    driver.CTX = driver.resolve_context(repo_arg=args.repo, config_path=args.config)
    print(json.dumps(review_case(args.input_file)))
