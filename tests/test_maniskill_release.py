from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from vla_runtime.tools.maniskill_release import (
    build_validation_paths,
    update_supported_host_doc,
    validate_supported_host_artifacts,
)


def _success_host_facts() -> dict:
    return {
        "python_version": "3.10.12",
        "os_release": {"version": "Ubuntu 22.04.5 LTS"},
        "nvidia_smi": {"stdout": "581.57, NVIDIA GeForce RTX 2080 Ti"},
        "platform": {"platform": "Linux-x86_64"},
        "doctor": {
            "make_ok": True,
            "reset_ok": True,
            "torch_version": "2.10.0+cu128",
            "mani_skill_version": "3.0.0b22",
            "sapien_version": "3.0.3",
        },
    }


def _success_doctor() -> dict:
    return {
        "make_ok": True,
        "reset_ok": True,
        "torch_version": "2.10.0+cu128",
        "mani_skill_version": "3.0.0b22",
        "sapien_version": "3.0.3",
    }


def _success_status() -> dict:
    return {
        "episode_id": "episode-1",
        "extra": {
            "mode": "gymnasium",
            "probe_ok": True,
        },
    }


class ManiSkillReleaseTest(unittest.TestCase):
    def test_build_validation_paths_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = build_validation_paths(tmpdir)
            self.assertEqual(paths.host_facts, Path(tmpdir) / "artifacts" / "maniskill_host_facts.json")
            self.assertEqual(paths.doctor, Path(tmpdir) / "artifacts" / "maniskill_doctor.json")
            self.assertEqual(paths.status, Path(tmpdir) / "artifacts" / "maniskill_pick_place" / "status.json")
            self.assertEqual(paths.real_demo_dir, Path(tmpdir) / "artifacts" / "maniskill_real_demo")

    def test_update_supported_host_doc_rewrites_record_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            doc_path = root / "maniskill_supported_host.md"
            doc_path.write_text(
                "# Supported ManiSkill Host\n\n## First green host record\n\n- Ubuntu:\n- NVIDIA driver:\n- Python:\n- torch:\n- mani_skill:\n- sapien:\n- Notes:\n\n## Footer\n",
                encoding="utf-8",
            )
            host_facts = root / "host_facts.json"
            doctor = root / "doctor.json"
            status = root / "status.json"
            host_facts.write_text(__import__("json").dumps(_success_host_facts()), encoding="utf-8")
            doctor.write_text(__import__("json").dumps(_success_doctor()), encoding="utf-8")
            status.write_text(__import__("json").dumps(_success_status()), encoding="utf-8")

            updated = update_supported_host_doc(
                doc_path=doc_path,
                host_facts_path=host_facts,
                doctor_path=doctor,
                status_path=status,
                notes="known-good-host",
            )

            self.assertIn("- Ubuntu: Ubuntu 22.04.5 LTS", updated)
            self.assertIn("- NVIDIA driver: 581.57, NVIDIA GeForce RTX 2080 Ti", updated)
            self.assertIn("- torch: 2.10.0+cu128", updated)
            self.assertIn("known-good-host", updated)
            self.assertIn("## Footer", updated)

    def test_validate_supported_host_artifacts_rejects_builtin_demo(self) -> None:
        with self.assertRaises(ValueError):
            validate_supported_host_artifacts(
                host_facts_payload=_success_host_facts(),
                doctor_payload=_success_doctor(),
                status_payload={"extra": {"mode": "builtin_demo", "probe_ok": True}},
            )

    def test_pin_script_updates_doc_from_artifacts(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            doc_path = root / "doc.md"
            doc_path.write_text(
                "# Supported ManiSkill Host\n\n## First green host record\n\n- Ubuntu:\n- NVIDIA driver:\n- Python:\n- torch:\n- mani_skill:\n- sapien:\n- Notes:\n",
                encoding="utf-8",
            )
            host_facts = root / "host_facts.json"
            doctor = root / "doctor.json"
            status = root / "status.json"
            import json

            host_facts.write_text(json.dumps(_success_host_facts()), encoding="utf-8")
            doctor.write_text(json.dumps(_success_doctor()), encoding="utf-8")
            status.write_text(json.dumps(_success_status()), encoding="utf-8")

            subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "scripts" / "pin_maniskill_supported_host.py"),
                    "--doc-path",
                    str(doc_path),
                    "--host-facts",
                    str(host_facts),
                    "--doctor",
                    str(doctor),
                    "--status",
                    str(status),
                ],
                check=True,
            )
            contents = doc_path.read_text(encoding="utf-8")
            self.assertIn("Ubuntu 22.04.5 LTS", contents)
            self.assertIn("2.10.0+cu128", contents)

    def test_runner_writes_failure_summary(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        script_path = repo_root / "scripts" / "run_maniskill_supported_host_validation.py"
        spec = importlib.util.spec_from_file_location("maniskill_validation_runner", script_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as tmpdir:
            summary_path = Path(tmpdir) / "summary.json"

            def fake_run_command(*, label, command, cwd, stdout_path=None):
                if label == "doctor":
                    raise subprocess.CalledProcessError(1, command, output="{}", stderr="")
                return {"label": label, "command": command, "returncode": 0, "stdout_path": str(stdout_path) if stdout_path else None}

            argv = [
                "runner",
                "--summary",
                str(summary_path),
            ]
            with mock.patch.object(module, "_run_command", side_effect=fake_run_command), mock.patch.object(
                module, "_default_python", return_value=sys.executable
            ), mock.patch.object(module, "_default_pip", return_value="pip"), mock.patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit) as exc_info:
                    module.main()

            self.assertEqual(exc_info.exception.code, 1)
            import json

            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["failed_step"], "doctor")
            self.assertEqual(summary["failure_returncode"], 1)
            self.assertEqual([step["label"] for step in summary["steps"]], ["pip_check", "collect_host_facts"])


if __name__ == "__main__":
    unittest.main()
