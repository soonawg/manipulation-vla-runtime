"""Helpers for diagnosing strict ManiSkill host readiness."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
import sys
from typing import Any

from vla_runtime.integrations.maniskill_cpu import find_lavapipe_icd, mani_skill_cpu_safe_mode


def detect_runtime_profile(repo_root: Path | None = None) -> str:
    root = repo_root or Path(__file__).resolve().parents[3]
    profile_path = root / ".venv" / ".profile"
    if profile_path.exists():
        return profile_path.read_text(encoding="utf-8").strip() or "unknown"
    return "unknown"


def _module_version(module: Any) -> str | None:
    return getattr(module, "__version__", None)


def collect_maniskill_env_report(
    env_id: str = "PickCube-v1",
    repo_root: Path | None = None,
    *,
    env_kwargs: dict[str, Any] | None = None,
    cpu_safe_mode: bool = False,
) -> dict[str, Any]:
    runtime_env_kwargs = env_kwargs or {
        "obs_mode": "rgbd",
        "control_mode": "pd_ee_delta_pose",
        "render_mode": "rgb_array",
    }
    report: dict[str, Any] = {
        "python_version": ".".join(str(part) for part in sys.version_info[:3]),
        "profile": detect_runtime_profile(repo_root),
        "torch_version": None,
        "torch_cuda_available": False,
        "gymnasium_version": None,
        "mani_skill_version": None,
        "sapien_version": None,
        "make_ok": False,
        "reset_ok": False,
        "failure_stage": None,
        "failure_repr": None,
        "cpu_safe_mode": cpu_safe_mode,
        "env_kwargs": runtime_env_kwargs,
        "lavapipe_icd": find_lavapipe_icd(),
    }
    env = None

    try:
        torch = import_module("torch")
        report["torch_version"] = _module_version(torch)
        report["torch_cuda_available"] = bool(torch.cuda.is_available())

        gymnasium = import_module("gymnasium")
        report["gymnasium_version"] = _module_version(gymnasium)

        with mani_skill_cpu_safe_mode(cpu_safe_mode):
            mani_skill = import_module("mani_skill")
            report["mani_skill_version"] = _module_version(mani_skill)
            import_module("mani_skill.envs")

            sapien = import_module("sapien")
            report["sapien_version"] = _module_version(sapien)

            env = gymnasium.make(
                env_id,
                **runtime_env_kwargs,
            )
        report["make_ok"] = True
        with mani_skill_cpu_safe_mode(cpu_safe_mode):
            env.reset()
        report["reset_ok"] = True
    except Exception as exc:
        if report["torch_version"] is None:
            report["failure_stage"] = "torch_import"
        elif report["gymnasium_version"] is None:
            report["failure_stage"] = "gymnasium_import"
        elif report["mani_skill_version"] is None:
            report["failure_stage"] = "mani_skill_import"
        elif report["sapien_version"] is None:
            report["failure_stage"] = "sapien_import"
        elif not report["make_ok"]:
            report["failure_stage"] = "env_make"
        else:
            report["failure_stage"] = "env_reset"
        report["failure_repr"] = repr(exc)
    finally:
        if env is not None and hasattr(env, "close"):
            env.close()

    return report
