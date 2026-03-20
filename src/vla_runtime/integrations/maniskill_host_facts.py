"""Collect host facts for supported ManiSkill validation runs."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import shutil
import subprocess
from typing import Any

from vla_runtime.integrations.maniskill_diagnostics import collect_maniskill_env_report, detect_runtime_profile


def _read_os_release() -> dict[str, str]:
    path = Path("/etc/os-release")
    if not path.exists():
        return {}
    output: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        output[key] = value.strip().strip('"')
    return output


def _run_command(command: list[str]) -> dict[str, Any]:
    executable = shutil.which(command[0])
    if executable is None:
        return {
            "available": False,
            "returncode": None,
            "stdout": "",
            "stderr": "",
        }
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return {
        "available": True,
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def collect_supported_host_facts(repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or Path(__file__).resolve().parents[3]
    os_release = _read_os_release()
    doctor = collect_maniskill_env_report(repo_root=root)
    nvidia_smi = _run_command(
        ["nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader"]
    )
    vulkaninfo = _run_command(["vulkaninfo", "--summary"])

    return {
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "cwd": str(root),
        "profile": detect_runtime_profile(root),
        "python_executable": os.path.realpath(os.sys.executable),
        "python_version": platform.python_version(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "platform": platform.platform(),
        },
        "os_release": {
            "name": os_release.get("NAME"),
            "version": os_release.get("VERSION"),
            "version_id": os_release.get("VERSION_ID"),
        },
        "nvidia_smi": nvidia_smi,
        "vulkaninfo": vulkaninfo,
        "doctor": doctor,
    }
