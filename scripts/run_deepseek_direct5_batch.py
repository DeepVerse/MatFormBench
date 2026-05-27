#!/usr/bin/env python3
"""Batch runner for DeepSeek Direct-5.

Examples:
  python scripts/run_deepseek_direct5_batch.py
  python scripts/run_deepseek_direct5_batch.py --levels L1 L2 --datasets Dataset-1 Dataset-2
  python scripts/run_deepseek_direct5_batch.py --task-registry task_registry.json

Before running, set:
  Linux/macOS: export DEEPSEEK_API_KEY="sk-..."
  PowerShell:  $env:DEEPSEEK_API_KEY="sk-..."
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ALGO = "DeepSeek_Direct_5"
KEY_ENV = "DEEPSEEK_API_KEY"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DeepSeek Direct-5 on one or more levels/datasets.")
    parser.add_argument("--task-registry", default="task_registry.json", help="Path to task_registry.json")
    parser.add_argument("--levels", nargs="+", default=["L1"], help="Levels to run, e.g. L1 L2")
    parser.add_argument("--datasets", nargs="+", default=["Dataset-1"], help="Datasets to run, e.g. Dataset-1 Dataset-2")
    parser.add_argument("--project-root", default=".", help="Project root containing run_batch_team_test_v2.py")
    parser.add_argument("--continue-on-error", action="store_true", help="Keep running remaining jobs if one job fails")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not os.environ.get(KEY_ENV):
        print(f"[ERROR] {KEY_ENV} is not set.", file=sys.stderr)
        print('Set it first, e.g. export DEEPSEEK_API_KEY="sk-..."', file=sys.stderr)
        return 1

    project_root = Path(args.project_root).resolve()
    runner = project_root / "run_batch_team_test_v2.py"
    if not runner.exists():
        print(f"[ERROR] Cannot find {runner}", file=sys.stderr)
        return 1

    total = len(args.levels) * len(args.datasets)
    failed = []
    idx = 0
    for level in args.levels:
        for dataset in args.datasets:
            idx += 1
            print("=" * 80, flush=True)
            print(f"[{idx}/{total}] Running {ALGO} | {level} | {dataset}", flush=True)
            cmd = [
                sys.executable,
                "-u",
                str(runner),
                "--task-registry",
                args.task_registry,
                "--algos",
                ALGO,
                "--levels",
                level,
                "--datasets",
                dataset,
            ]
            rc = subprocess.run(cmd, cwd=str(project_root)).returncode
            if rc != 0:
                failed.append((level, dataset, rc))
                print(f"[FAIL] {ALGO} | {level} | {dataset} | exit_code={rc}", flush=True)
                if not args.continue_on_error:
                    return rc

    print("=" * 80, flush=True)
    if failed:
        print(f"Finished with failures: {len(failed)}", flush=True)
        for level, dataset, rc in failed:
            print(f"  - {ALGO} | {level} | {dataset} | exit_code={rc}", flush=True)
        return 1
    print("Finished successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
