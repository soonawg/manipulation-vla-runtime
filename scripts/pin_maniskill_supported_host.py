#!/usr/bin/env python3
"""Update the supported-host doc from a successful ManiSkill validation run."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vla_runtime.tools.maniskill_release import build_validation_paths, update_supported_host_doc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pin the first green ManiSkill host into the docs")
    parser.add_argument(
        "--doc-path",
        type=Path,
        default=REPO_ROOT / "docs" / "maniskill_supported_host.md",
    )
    parser.add_argument("--host-facts", type=Path, default=None)
    parser.add_argument("--doctor", type=Path, default=None)
    parser.add_argument("--status", type=Path, default=None)
    parser.add_argument("--notes", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    paths = build_validation_paths(
        REPO_ROOT,
        host_facts=args.host_facts,
        doctor=args.doctor,
        status=args.status,
    )
    update_supported_host_doc(
        doc_path=args.doc_path,
        host_facts_path=paths.host_facts,
        doctor_path=paths.doctor,
        status_path=paths.status,
        notes=args.notes,
    )
    print(args.doc_path)


if __name__ == "__main__":
    main()
