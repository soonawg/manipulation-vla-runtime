from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from vla_runtime.config import load_config


class ConfigAndDemoScriptTest(unittest.TestCase):
    def test_load_config_records_base_dir(self) -> None:
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "maniskill_pick_place.yaml")
        self.assertIn("__config_dir__", config)

    def test_load_config_expands_environment_variables(self) -> None:
        config_path = Path(__file__).resolve().parents[1] / "configs" / "lerobot_local_real.yaml"
        with mock.patch.dict("os.environ", {"VLA_RUNTIME_LEROBOT_MODEL_PATH": "/tmp/local-model"}):
            config = load_config(config_path)
        self.assertEqual(config["policy"]["config"]["model_path"], "/tmp/local-model")

    def test_export_demo_script_creates_status_and_replay_files(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmpdir:
            subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "scripts" / "export_canonical_demo.py"),
                    "--output-dir",
                    tmpdir,
                    "--steps",
                    "8",
                ],
                check=True,
            )
            self.assertTrue((Path(tmpdir) / "canonical_demo_status.json").exists())
            self.assertTrue((Path(tmpdir) / "canonical_demo_events.jsonl").exists())
            self.assertTrue((Path(tmpdir) / "canonical_demo_replay.jsonl").exists())
            self.assertTrue((Path(tmpdir) / "canonical_demo.gif").exists())


if __name__ == "__main__":
    unittest.main()
