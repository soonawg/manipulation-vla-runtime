#!/usr/bin/env python3
"""Collect host facts for a supported ManiSkill validation run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vla_runtime.integrations.maniskill_host_facts import collect_supported_host_facts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect ManiSkill host facts")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "artifacts" / "maniskill_host_facts.json",
        help="Optional path to write the collected JSON report",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = collect_supported_host_facts(repo_root=REPO_ROOT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0)


if __name__ == "__main__":
    main()
