from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

from vla_runtime import cli
from vla_runtime.integrations.maniskill_diagnostics import collect_maniskill_env_report


class _FakeEnv:
    def __init__(self, *, reset_error: Exception | None = None) -> None:
        self._reset_error = reset_error
        self.closed = False

    def reset(self):
        if self._reset_error is not None:
            raise self._reset_error
        return {}, {}

    def close(self) -> None:
        self.closed = True


class _FakeGymnasium:
    __version__ = "0.99.0"

    def __init__(self, env: _FakeEnv) -> None:
        self._env = env

    def make(self, env_id: str, **kwargs: object) -> _FakeEnv:
        self.last_env_id = env_id
        self.last_kwargs = kwargs
        return self._env


class CliAndDiagnosticsTest(unittest.TestCase):
    def test_run_command_returns_failure_payload_for_strict_maniskill_backend(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        args = argparse.Namespace(
            config=repo_root / "configs" / "maniskill_pick_place.yaml",
            steps=1,
            status_path=None,
            status_json=False,
        )
        with mock.patch("vla_runtime.integrations.maniskill.import_module", side_effect=ImportError("missing")):
            exit_code, payload = asyncio.run(cli.run_command(args))
        self.assertEqual(exit_code, 1)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["failure_stage"], "initialize")
        self.assertEqual(payload["backend_name"], "maniskill")
        self.assertEqual(payload["backend_status"]["failure_stage"], "gymnasium_probe_failed")
        self.assertIn("ImportError", payload["failure_repr"])

        with tempfile.TemporaryDirectory() as tmpdir:
            status_path = Path(tmpdir) / "status.json"
            cli._write_status(status_path, payload)
            written = json.loads(status_path.read_text(encoding="utf-8"))
        self.assertEqual(written["failure_stage"], "initialize")
        self.assertEqual(written["backend_name"], "maniskill")

    def test_collect_maniskill_env_report_success(self) -> None:
        fake_env = _FakeEnv()
        fake_gymnasium = _FakeGymnasium(fake_env)
        fake_torch = SimpleNamespace(
            __version__="2.0.0",
            cuda=SimpleNamespace(is_available=lambda: True),
        )
        fake_modules = {
            "torch": fake_torch,
            "gymnasium": fake_gymnasium,
            "mani_skill": SimpleNamespace(__version__="3.0.0"),
            "mani_skill.envs": object(),
            "sapien": SimpleNamespace(__version__="3.0.0"),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            profile_path = Path(tmpdir) / ".venv" / ".profile"
            profile_path.parent.mkdir(parents=True, exist_ok=True)
            profile_path.write_text("maniskill\n", encoding="utf-8")

            with mock.patch(
                "vla_runtime.integrations.maniskill_diagnostics.import_module",
                side_effect=lambda name: fake_modules[name],
            ):
                report = collect_maniskill_env_report(repo_root=Path(tmpdir))

        self.assertEqual(report["profile"], "maniskill")
        self.assertEqual(report["torch_version"], "2.0.0")
        self.assertTrue(report["torch_cuda_available"])
        self.assertEqual(report["gymnasium_version"], "0.99.0")
        self.assertEqual(report["mani_skill_version"], "3.0.0")
        self.assertEqual(report["sapien_version"], "3.0.0")
        self.assertTrue(report["make_ok"])
        self.assertTrue(report["reset_ok"])
        self.assertIsNone(report["failure_stage"])
        self.assertTrue(fake_env.closed)

    def test_collect_maniskill_env_report_records_reset_failure(self) -> None:
        fake_env = _FakeEnv(reset_error=RuntimeError("broken reset"))
        fake_gymnasium = _FakeGymnasium(fake_env)
        fake_torch = SimpleNamespace(
            __version__="2.0.0",
            cuda=SimpleNamespace(is_available=lambda: False),
        )
        fake_modules = {
            "torch": fake_torch,
            "gymnasium": fake_gymnasium,
            "mani_skill": SimpleNamespace(__version__="3.0.0"),
            "mani_skill.envs": object(),
            "sapien": SimpleNamespace(__version__="3.0.0"),
        }

        with mock.patch(
            "vla_runtime.integrations.maniskill_diagnostics.import_module",
            side_effect=lambda name: fake_modules[name],
        ):
            report = collect_maniskill_env_report()

        self.assertTrue(report["make_ok"])
        self.assertFalse(report["reset_ok"])
        self.assertEqual(report["failure_stage"], "env_reset")
        self.assertIn("broken reset", report["failure_repr"])
        self.assertTrue(fake_env.closed)

    def test_collect_maniskill_env_report_cpu_headless_passes_env_kwargs(self) -> None:
        fake_env = _FakeEnv()
        fake_gymnasium = _FakeGymnasium(fake_env)
        fake_torch = SimpleNamespace(
            __version__="2.0.0",
            cuda=SimpleNamespace(is_available=lambda: False),
        )
        fake_modules = {
            "torch": fake_torch,
            "gymnasium": fake_gymnasium,
            "mani_skill": SimpleNamespace(__version__="3.0.0"),
            "mani_skill.envs": object(),
            "sapien": SimpleNamespace(__version__="3.0.0"),
        }

        with mock.patch(
            "vla_runtime.integrations.maniskill_diagnostics.import_module",
            side_effect=lambda name: fake_modules[name],
        ):
            report = collect_maniskill_env_report(
                env_kwargs={
                    "obs_mode": "state_dict",
                    "control_mode": "pd_ee_delta_pose",
                    "render_mode": None,
                    "sim_backend": "cpu",
                    "render_backend": "none",
                },
                cpu_safe_mode=True,
            )

        self.assertTrue(report["cpu_safe_mode"])
        self.assertTrue(report["make_ok"])
        self.assertTrue(report["reset_ok"])
        self.assertEqual(fake_gymnasium.last_kwargs["sim_backend"], "cpu")
        self.assertEqual(fake_gymnasium.last_kwargs["render_backend"], "none")


if __name__ == "__main__":
    unittest.main()
