#!/usr/bin/env python3
"""Check whether the current host can run the strict ManiSkill validation path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vla_runtime.integrations.maniskill_diagnostics import collect_maniskill_env_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Diagnose ManiSkill runtime readiness")
    parser.add_argument("--env-id", default="PickCube-v1")
    parser.add_argument(
        "--cpu-headless",
        action="store_true",
        help="Use cpu/state_dict/headless env settings with CPU-safe compatibility shims.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    env_kwargs = None
    if args.cpu_headless:
        env_kwargs = {
            "obs_mode": "state_dict",
            "control_mode": "pd_ee_delta_pose",
            "render_mode": None,
            "sim_backend": "cpu",
            "render_backend": "none",
        }
    report = collect_maniskill_env_report(
        env_id=args.env_id,
        repo_root=REPO_ROOT,
        env_kwargs=env_kwargs,
        cpu_safe_mode=args.cpu_headless,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["reset_ok"] else 1)


if __name__ == "__main__":
    main()
