from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from vla_runtime.adapters.mock import MockPolicyAdapter
from vla_runtime.core.types import ActionCommand
from vla_runtime.core.replay import ReplayReader
from vla_runtime.core.runtime import RuntimeConfig, RuntimeSession
from vla_runtime.integrations.maniskill import ManiSkillBackend


class FakeManiSkillEnv:
    def __init__(self) -> None:
        self.pose = [0.0, 0.0, 0.15, 0.0, 0.0, 0.0]
        self.gripper = 0.0

    def reset(self):
        self.pose = [0.0, 0.0, 0.15, 0.0, 0.0, 0.0]
        self.gripper = 0.0
        return self._observation(), {}

    def step(self, action):
        for index in range(3):
            self.pose[index] += float(action[index])
        for index in range(3):
            self.pose[3 + index] += float(action[3 + index])
        self.gripper = float(action[-1])
        return self._observation(), 0.0, False, False, {}

    def _observation(self):
        return {
            "sensor_data": {
                "base_camera": {
                    "rgb": [[[0, 0, 0], [255, 0, 0]]],
                }
            },
            "agent": {
                "qpos": [0.0] * 6,
            },
            "extra": {
                "tcp_pose": list(self.pose),
                "gripper": self.gripper,
                "task_id": "PickCube-v1",
            },
        }


def make_fake_env(**_: object) -> FakeManiSkillEnv:
    return FakeManiSkillEnv()


class RuntimeIntegrationTest(unittest.TestCase):
    def test_maniskill_backend_runtime_creates_logs_and_replay(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            policy = MockPolicyAdapter()
            policy.load({"seed": 5, "action_scale": 0.01})
            backend = ManiSkillBackend(
                env_id="PickCube-v1",
                task_instruction="pick up the cube and place it on the goal",
                workspace_bounds=((-0.3, -0.3, 0.0), (0.3, 0.3, 0.5)),
                env_factory=make_fake_env,
            )
            session = RuntimeSession(
                backend=backend,
                policy=policy,
                runtime_config=RuntimeConfig(
                    control_hz=50.0,
                    policy_hz=10.0,
                    policy_timeout_ms=100,
                    max_steps=4,
                    log_dir=tmpdir,
                ),
            )
            status = asyncio.run(session.run_episode(max_steps=4))
            self.assertEqual(status.backend_name, "maniskill")
            self.assertEqual(status.extra["mode"], "factory")
            self.assertTrue(status.extra["probe_ok"])
            self.assertTrue((Path(tmpdir) / "events.jsonl").exists())
            reader = ReplayReader(Path(tmpdir) / "replay")
            records = reader.timeline()
            self.assertEqual(len(records), 4)
            frames = reader.load_frames(records[0])
            self.assertIn("rgb_front", frames)

    def test_builtin_pickcube_fallback_runs_without_gymnasium(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            policy = MockPolicyAdapter()
            policy.load({"seed": 5, "action_scale": 0.01})
            backend = ManiSkillBackend(
                env_id="PickCube-v1",
                task_instruction="pick up the cube and place it on the goal",
                workspace_bounds=((-0.35, -0.35, 0.0), (0.35, 0.35, 0.5)),
            )
            session = RuntimeSession(
                backend=backend,
                policy=policy,
                runtime_config=RuntimeConfig(
                    control_hz=30.0,
                    policy_hz=10.0,
                    policy_timeout_ms=100,
                    max_steps=3,
                    log_dir=tmpdir,
                ),
            )
            with mock.patch("vla_runtime.integrations.maniskill.import_module", side_effect=ImportError("missing")):
                status = asyncio.run(session.run_episode(max_steps=3))
            self.assertEqual(status.backend_name, "maniskill")
            self.assertEqual(status.extra["mode"], "builtin_demo")
            self.assertTrue(status.extra["probe_ok"])
            self.assertIn("fallback_reason", status.extra)
            self.assertTrue((Path(tmpdir) / "events.jsonl").exists())
            reader = ReplayReader(Path(tmpdir) / "replay")
            frames = reader.load_frames(reader.timeline()[0])
            self.assertGreater(len(frames["rgb_front"]), 0)

    def test_strict_maniskill_config_raises_when_probe_fails(self) -> None:
        backend = ManiSkillBackend(
            env_id="PickCube-v1",
            task_instruction="pick up the cube and place it on the goal",
            workspace_bounds=((-0.35, -0.35, 0.0), (0.35, 0.35, 0.5)),
            allow_builtin_fallback=False,
        )
        with mock.patch("vla_runtime.integrations.maniskill.import_module", side_effect=ImportError("missing")):
            with self.assertRaises(RuntimeError):
                backend.connect()

    def test_strict_maniskill_runtime_logs_backend_connect_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            policy = MockPolicyAdapter()
            policy.load({"seed": 1})
            backend = ManiSkillBackend(
                env_id="PickCube-v1",
                task_instruction="pick up the cube and place it on the goal",
                workspace_bounds=((-0.35, -0.35, 0.0), (0.35, 0.35, 0.5)),
                allow_builtin_fallback=False,
            )
            session = RuntimeSession(
                backend=backend,
                policy=policy,
                runtime_config=RuntimeConfig(log_dir=tmpdir),
            )
            with mock.patch("vla_runtime.integrations.maniskill.import_module", side_effect=ImportError("missing")):
                with self.assertRaises(RuntimeError):
                    asyncio.run(session.run_episode(max_steps=1))

            events = (Path(tmpdir) / "events.jsonl").read_text(encoding="utf-8").splitlines()
            record = json.loads(events[0])
            self.assertEqual(record["event_type"], "backend_connect_failed")
            self.assertEqual(record["backend_name"], "maniskill")
            self.assertEqual(record["failure_stage"], "backend_connect")
            self.assertEqual(record["backend_status"]["failure_stage"], "gymnasium_probe_failed")
            self.assertIn("ImportError", record["failure_repr"])

    def test_pickcube_observation_prefers_canonical_nested_keys(self) -> None:
        backend = ManiSkillBackend(
            env_id="PickCube-v1",
            task_instruction="pick up the cube and place it on the goal",
            workspace_bounds=((-0.35, -0.35, 0.0), (0.35, 0.35, 0.5)),
            env_factory=make_fake_env,
        )
        backend.connect()
        raw_obs = {
            "sensor_data": {
                "base_camera": {
                    "rgb": [[[1, 2, 3]]],
                }
            },
            "agent": {
                "qpos": [1.0] * 6,
            },
            "extra": {
                "tcp_pose": [0.1, 0.2, 0.3, 0.0, 0.1, 0.2],
                "gripper": 0.75,
                "task_id": "pickcube-canonical",
            },
            "rgb_front": [[[255, 255, 255]]],
            "joint_positions": [9.0] * 6,
            "ee_pose": [9.0] * 6,
            "gripper_state": 0.1,
            "task_id": "fallback-task-id",
        }
        observation = backend._to_observation(raw_obs)
        self.assertEqual(observation["rgb_front"], [[[1, 2, 3]]])
        self.assertEqual(observation["joint_positions"], [1.0] * 6)
        self.assertEqual(observation["ee_pose"], [0.1, 0.2, 0.3, 0.0, 0.1, 0.2])
        self.assertEqual(observation["gripper_state"], 0.75)
        self.assertEqual(observation["task_id"], "pickcube-canonical")

    def test_apply_action_uses_numpy_vector_for_maniskill_env(self) -> None:
        backend = ManiSkillBackend(
            env_id="PickCube-v1",
            task_instruction="pick up the cube and place it on the goal",
            workspace_bounds=((-0.35, -0.35, 0.0), (0.35, 0.35, 0.5)),
            env_factory=make_fake_env,
        )
        backend.connect()
        action = ActionCommand(
            delta_xyz=[0.01, 0.0, 0.0],
            delta_rpy=[0.0, 0.0, 0.0],
            gripper=0.25,
            source_policy="test",
            latency_ms=1.0,
            sequence_id=1,
        )
        backend.apply_action(action)
        self.assertGreater(backend.get_observation()["ee_pose"][0], 0.0)


if __name__ == "__main__":
    unittest.main()
