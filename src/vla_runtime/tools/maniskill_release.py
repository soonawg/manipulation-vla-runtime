"""Helpers for supported-host ManiSkill validation and doc pinning."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ManiSkillValidationPaths:
    repo_root: Path
    host_facts: Path
    doctor: Path
    status: Path
    real_demo_dir: Path


def build_validation_paths(
    repo_root: str | Path,
    *,
    host_facts: str | Path | None = None,
    doctor: str | Path | None = None,
    status: str | Path | None = None,
    real_demo_dir: str | Path | None = None,
) -> ManiSkillValidationPaths:
    root = Path(repo_root).resolve()
    return ManiSkillValidationPaths(
        repo_root=root,
        host_facts=(root / "artifacts" / "maniskill_host_facts.json") if host_facts is None else Path(host_facts).resolve(),
        doctor=(root / "artifacts" / "maniskill_doctor.json") if doctor is None else Path(doctor).resolve(),
        status=(
            root / "artifacts" / "maniskill_pick_place" / "status.json"
            if status is None
            else Path(status).resolve()
        ),
        real_demo_dir=(
            root / "artifacts" / "maniskill_real_demo"
            if real_demo_dir is None
            else Path(real_demo_dir).resolve()
        ),
    )


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _supported_backend_section(status_payload: dict[str, Any]) -> dict[str, Any]:
    if isinstance(status_payload.get("extra"), dict):
        return dict(status_payload["extra"])
    if isinstance(status_payload.get("backend_status"), dict):
        return dict(status_payload["backend_status"])
    return {}


def validate_supported_host_artifacts(
    *,
    host_facts_payload: dict[str, Any],
    doctor_payload: dict[str, Any],
    status_payload: dict[str, Any],
) -> None:
    if host_facts_payload.get("doctor", {}).get("reset_ok") is not True:
        raise ValueError("host facts do not show a successful ManiSkill doctor run")
    if doctor_payload.get("make_ok") is not True or doctor_payload.get("reset_ok") is not True:
        raise ValueError("doctor payload does not indicate a successful host")
    backend = _supported_backend_section(status_payload)
    if status_payload.get("ok") is False:
        raise ValueError("strict runtime status payload is a failure payload, not a green run")
    if backend.get("probe_ok") is not True:
        raise ValueError("strict runtime status does not show probe_ok=true")
    if backend.get("mode") == "builtin_demo":
        raise ValueError("strict runtime status shows builtin_demo mode, not a real ManiSkill run")


def build_supported_host_record(
    *,
    host_facts_payload: dict[str, Any],
    doctor_payload: dict[str, Any],
    status_payload: dict[str, Any],
    notes: str | None = None,
) -> dict[str, str]:
    validate_supported_host_artifacts(
        host_facts_payload=host_facts_payload,
        doctor_payload=doctor_payload,
        status_payload=status_payload,
    )
    os_release = host_facts_payload.get("os_release", {})
    nvidia_smi = host_facts_payload.get("nvidia_smi", {})
    doctor = doctor_payload
    platform = host_facts_payload.get("platform", {})
    note_parts = [
        f"platform={platform.get('platform')}",
        f"doctor_stage={doctor.get('failure_stage') or 'success'}",
    ]
    if notes:
        note_parts.append(notes)
    return {
        "Ubuntu": str(os_release.get("version") or os_release.get("name") or "unknown"),
        "NVIDIA driver": str(nvidia_smi.get("stdout") or "unknown"),
        "Python": str(host_facts_payload.get("python_version") or "unknown"),
        "torch": str(doctor.get("torch_version") or "unknown"),
        "mani_skill": str(doctor.get("mani_skill_version") or "unknown"),
        "sapien": str(doctor.get("sapien_version") or "unknown"),
        "Notes": "; ".join(note_parts),
    }


def render_supported_host_record(record: dict[str, str]) -> str:
    ordered_fields = [
        "Ubuntu",
        "NVIDIA driver",
        "Python",
        "torch",
        "mani_skill",
        "sapien",
        "Notes",
    ]
    return "\n".join(f"- {field}: {record.get(field, 'unknown')}" for field in ordered_fields)


def update_supported_host_doc(
    *,
    doc_path: str | Path,
    host_facts_path: str | Path,
    doctor_path: str | Path,
    status_path: str | Path,
    notes: str | None = None,
) -> str:
    doc_file = Path(doc_path)
    contents = doc_file.read_text(encoding="utf-8")
    marker = "## First green host record"
    if marker not in contents:
        raise ValueError(f"Could not find '{marker}' in {doc_file}")

    record = build_supported_host_record(
        host_facts_payload=load_json(host_facts_path),
        doctor_payload=load_json(doctor_path),
        status_payload=load_json(status_path),
        notes=notes,
    )
    new_section = marker + "\n\n" + render_supported_host_record(record)
    prefix, _, remainder = contents.partition(marker)
    if "\n## " in remainder:
        _, separator, suffix = remainder.partition("\n## ")
        updated = prefix + new_section + separator + suffix
    else:
        updated = prefix + new_section + "\n"
    doc_file.write_text(updated, encoding="utf-8")
    return updated
