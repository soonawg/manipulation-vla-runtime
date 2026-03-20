#!/usr/bin/env python3
"""Render a self-contained HTML replay viewer for a runtime log directory."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vla_runtime.tools.replay_report import write_replay_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render an HTML replay report")
    parser.add_argument("--log-dir", type=Path, required=True, help="Runtime log directory containing events.jsonl and replay/")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output HTML path. Defaults to <log-dir>/replay_report.html",
    )
    parser.add_argument("--max-preview-edge", type=int, default=96)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_path = write_replay_report(
        args.log_dir,
        output_path=args.output,
        max_preview_edge=args.max_preview_edge,
    )
    print(output_path)


if __name__ == "__main__":
    main()
