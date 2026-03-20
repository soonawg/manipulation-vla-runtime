#!/usr/bin/env python3
"""Run the supported-host ManiSkill validation sequence inside an existing .venv."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vla_runtime.tools.maniskill_release import ManiSkillValidationPaths, build_validation_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the strict ManiSkill supported-host validation sequence")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--fps", type=int, default=6)
    parser.add_argument("--host-facts", type=Path, default=None)
    parser.add_argument("--doctor", type=Path, default=None)
    parser.add_argument("--status", type=Path, default=None)
    parser.add_argument("--real-demo-output-dir", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=REPO_ROOT / "artifacts" / "maniskill_validation_summary.json")
    parser.add_argument("--pin-docs", action="store_true")
    parser.add_argument("--notes", default=None)
    return parser


def _run_command(
    *,
    label: str,
    command: list[str],
    cwd: Path,
    stdout_path: Path | None = None,
) -> dict[str, Any]:
    result = subprocess.run(
        command,
        cwd=cwd,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )
    if stdout_path is not None:
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_path.write_text(result.stdout, encoding="utf-8")
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    payload = {
        "label": label,
        "command": command,
        "returncode": result.returncode,
        "stdout_path": str(stdout_path) if stdout_path is not None else None,
    }
    if result.returncode != 0:
        raise subprocess.CalledProcessError(
            result.returncode,
            command,
            output=result.stdout,
            stderr=result.stderr,
        )
    return payload


def _write_summary(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _default_python() -> str:
    candidate = REPO_ROOT / ".venv" / "bin" / "python"
    if candidate.exists():
        return str(candidate)
    return sys.executable


def _default_pip() -> str:
    candidate = REPO_ROOT / ".venv" / "bin" / "pip"
    if candidate.exists():
        return str(candidate)
    return "pip"


def _pin_docs(python_bin: str, paths: ManiSkillValidationPaths, notes: str | None) -> list[str]:
    command = [
        python_bin,
        str(REPO_ROOT / "scripts" / "pin_maniskill_supported_host.py"),
        "--host-facts",
        str(paths.host_facts),
        "--doctor",
        str(paths.doctor),
        "--status",
        str(paths.status),
    ]
    if notes:
        command.extend(["--notes", notes])
    return command


def main() -> None:
    args = build_parser().parse_args()
    paths = build_validation_paths(
        REPO_ROOT,
        host_facts=args.host_facts,
        doctor=args.doctor,
        status=args.status,
        real_demo_dir=args.real_demo_output_dir,
    )
    python_bin = _default_python()
    pip_bin = _default_pip()
    summary: dict[str, Any] = {
        "ok": False,
        "steps": [],
        "paths": {
            "host_facts": str(paths.host_facts),
            "doctor": str(paths.doctor),
            "status": str(paths.status),
            "real_demo_dir": str(paths.real_demo_dir),
        },
    }
    current_label = "unknown"
    try:
        current_label = "pip_check"
        summary["steps"].append(
            _run_command(
                label=current_label,
                command=[pip_bin, "check"],
                cwd=REPO_ROOT,
            )
        )
        current_label = "collect_host_facts"
        summary["steps"].append(
            _run_command(
                label=current_label,
                command=[
                    python_bin,
                    str(REPO_ROOT / "scripts" / "collect_maniskill_host_facts.py"),
                    "--output",
                    str(paths.host_facts),
                ],
                cwd=REPO_ROOT,
            )
        )
        current_label = "doctor"
        summary["steps"].append(
            _run_command(
                label=current_label,
                command=[python_bin, str(REPO_ROOT / "scripts" / "check_maniskill_env.py")],
                cwd=REPO_ROOT,
                stdout_path=paths.doctor,
            )
        )
        current_label = "strict_runtime"
        summary["steps"].append(
            _run_command(
                label=current_label,
                command=[
                    python_bin,
                    "-m",
                    "vla_runtime.cli",
                    "configs/maniskill_pick_place.yaml",
                    "--steps",
                    str(args.steps),
                    "--status-path",
                    str(paths.status),
                    "--status-json",
                ],
                cwd=REPO_ROOT,
            )
        )
        current_label = "export_real_demo"
        summary["steps"].append(
            _run_command(
                label=current_label,
                command=[
                    python_bin,
                    str(REPO_ROOT / "scripts" / "export_canonical_demo.py"),
                    "--config",
                    str(REPO_ROOT / "configs" / "maniskill_pick_place.yaml"),
                    "--output-dir",
                    str(paths.real_demo_dir),
                    "--steps",
                    str(args.steps),
                    "--fps",
                    str(args.fps),
                ],
                cwd=REPO_ROOT,
            )
        )
        if args.pin_docs:
            current_label = "pin_docs"
            summary["steps"].append(
                _run_command(
                    label=current_label,
                    command=_pin_docs(python_bin, paths, args.notes),
                    cwd=REPO_ROOT,
                )
            )
        summary["ok"] = True
        _write_summary(args.summary, summary)
        print(args.summary)
    except subprocess.CalledProcessError as exc:
        summary["failed_step"] = current_label
        summary["failure_command"] = exc.cmd
        summary["failure_returncode"] = exc.returncode
        _write_summary(args.summary, summary)
        raise SystemExit(exc.returncode)


if __name__ == "__main__":
    main()
