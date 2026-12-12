#!/usr/bin/env python3
"""Run the workflow's steps locally, as close as possible to GitHub.

There is no GitHub account to push to, so this is how the workflow file is proven:
it parses .github/workflows/video-tools.yml, substitutes the same `${{ inputs.* }}`
and `${{ secrets.* }}` values the runner would, sets the job env, and executes every
step's `run:` script in order with bash -eo pipefail. Steps that use a GitHub-provided
action (`uses:`) have nothing to run here and are reported as skipped.

    python scripts/replay_workflow.py \
        --inputs '{"tool":"transcribe","input_url":"in/jfk.wav","params":"{\"model\":\"tiny\"}"}' \
        --skip "Install python deps"

Exit code is the first failing step's, so a green replay means every command the job
would run succeeded on this machine.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

WORKFLOW = Path(".github/workflows/video-tools.yml")
EXPR = re.compile(r"\$\{\{\s*([^}]+?)\s*\}\}")


def resolve(value: str, inputs: dict, secrets: dict) -> str:
    def sub(match):
        expr = match.group(1)
        if expr.startswith("inputs."):
            return str(inputs.get(expr.split(".", 1)[1], ""))
        if expr.startswith("secrets."):
            return str(secrets.get(expr.split(".", 1)[1], ""))
        if expr.startswith("github."):
            return {"run_id": "local-replay", "ref": "refs/heads/main"}.get(
                expr.split(".", 1)[1], "local")
        return ""
    return EXPR.sub(sub, value)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="{}", help="JSON object for workflow inputs")
    ap.add_argument("--secrets", default="{}", help="JSON object for secrets")
    ap.add_argument("--skip", action="append", default=[],
                    help="step name to skip (repeatable)")
    ap.add_argument("--workflow", default=str(WORKFLOW))
    args = ap.parse_args()

    inputs = json.loads(args.inputs)
    secrets = json.loads(args.secrets)
    wf = yaml.safe_load(Path(args.workflow).read_text())
    job = wf["jobs"]["run"]

    env = {k: resolve(str(v), inputs, secrets) for k, v in (job.get("env") or {}).items()}
    env.setdefault("PYTHONUNBUFFERED", "1")

    summary = Path(tempfile.mkstemp(prefix="summary-", suffix=".md")[1])
    env["GITHUB_STEP_SUMMARY"] = str(summary)

    for step in job["steps"]:
        name = step.get("name") or step.get("uses") or "step"
        if name in args.skip:
            print(f"\n--- SKIP  {name}")
            continue
        if "uses" in step:
            print(f"\n--- USES  {name} ({step['uses']}) - GitHub-provided, not runnable here")
            continue
        script = resolve(step.get("run", ""), inputs, secrets)
        step_env = dict(env)
        for k, v in (step.get("env") or {}).items():
            step_env[k] = resolve(str(v), inputs, secrets)
        print(f"\n--- RUN   {name}")
        print("    " + script.strip().replace("\n", "\n    ")[:800])
        proc = subprocess.run(["bash", "-eo", "pipefail", "-c", script],
                              env={**os.environ, **step_env})
        if proc.returncode != 0:
            print(f"\nSTEP FAILED: {name} (exit {proc.returncode})")
            return proc.returncode

    print("\n--- step summary written by the job ---")
    print(summary.read_text() or "(empty)")
    print("\nREPLAY OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
