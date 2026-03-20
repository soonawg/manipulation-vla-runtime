from __future__ import annotations

import asyncio
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from vla_runtime.adapters.mock import MockPolicyAdapter
from vla_runtime.core.runtime import RuntimeConfig, RuntimeSession
from vla_runtime.integrations.dummy import DummyBackend
from vla_runtime.tools.replay_report import build_replay_payload, write_replay_report


async def _generate_run(log_dir: str) -> None:
    policy = MockPolicyAdapter()
    policy.load({"seed": 7, "action_scale": 0.01})
    session = RuntimeSession(
        backend=DummyBackend(),
        policy=policy,
        runtime_config=RuntimeConfig(
            max_steps=3,
            log_dir=log_dir,
            control_hz=20.0,
            policy_hz=5.0,
        ),
    )
    await session.run_episode(max_steps=3)


class ReplayReportTest(unittest.TestCase):
    def test_build_replay_payload_and_html_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            asyncio.run(_generate_run(tmpdir))
            payload = build_replay_payload(tmpdir, max_preview_edge=32)
            self.assertEqual(payload["summary"]["step_count"], 3)
            self.assertEqual(payload["summary"]["event_types"]["backend_initialized"], 1)
            self.assertEqual(len(payload["records"]), 3)
            self.assertIsNotNone(payload["records"][0]["rgb_front_preview"])

            output_path = write_replay_report(tmpdir)
            html = output_path.read_text(encoding="utf-8")
            self.assertIn("Replay Timeline", html)
            self.assertIn("backend_initialized", html)
            self.assertIn("dummy", html)
            self.assertIn("step-search", html)
            self.assertIn("event-search", html)
            self.assertIn("All policies", html)

    def test_render_replay_report_script_creates_html(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmpdir:
            asyncio.run(_generate_run(tmpdir))
            output_path = Path(tmpdir) / "report.html"
            subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "scripts" / "render_replay_report.py"),
                    "--log-dir",
                    tmpdir,
                    "--output",
                    str(output_path),
                ],
                check=True,
            )
            self.assertTrue(output_path.exists())
            html = output_path.read_text(encoding="utf-8")
            self.assertIn("Replay Timeline", html)
            self.assertIn("No events match the current filters.", html)


if __name__ == "__main__":
    unittest.main()
