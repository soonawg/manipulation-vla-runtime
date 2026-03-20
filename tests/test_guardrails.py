from __future__ import annotations

import unittest

from vla_runtime.core.guards import GuardConfig, GuardrailPipeline, make_hold_action
from vla_runtime.core.types import ActionCommand, Observation


class GuardrailsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.observation = Observation.from_mapping(
            {
                "instruction": "pick",
                "rgb_front": [[[0, 0, 0]]],
                "joint_positions": [0, 0, 0, 0, 0, 0],
                "ee_pose": [0.0, 0.0, 0.2, 0.0, 0.0, 0.0],
                "gripper_state": 0.2,
                "timestamp_ms": 100,
            }
        )
        self.pipeline = GuardrailPipeline(GuardConfig(max_delta_xyz=0.05, max_delta_rpy=0.2, stale_after_ms=50))
        self.workspace_bounds = ((-0.1, -0.1, 0.1), (0.1, 0.1, 0.3))

    def test_workspace_and_gripper_clamping(self) -> None:
        action = ActionCommand.from_mapping(
            {
                "delta_xyz": [1.0, 0.0, 0.0],
                "delta_rpy": [0.0, 0.0, 1.0],
                "gripper": 2.0,
                "source_policy": "mock",
                "latency_ms": 0.0,
                "sequence_id": 1,
            }
        )
        result = self.pipeline.apply(
            observation=self.observation,
            action=action,
            workspace_bounds=self.workspace_bounds,
            now_ms=100,
        )
        self.assertTrue(result.clamped)
        self.assertEqual(result.action.gripper, 1.0)
        self.assertLessEqual(result.action.delta_xyz[0], 0.05)
        self.assertLessEqual(result.action.delta_rpy[2], 0.2)

    def test_stale_observation_uses_hold_action(self) -> None:
        action = make_hold_action(self.observation, "mock", 1)
        result = self.pipeline.apply(
            observation=self.observation,
            action=action,
            workspace_bounds=self.workspace_bounds,
            now_ms=1000,
        )
        self.assertEqual(result.rejection_reason, "stale_observation")
        self.assertEqual(result.action.delta_xyz, [0.0, 0.0, 0.0])

    def test_e_stop_triggers_hard_stop(self) -> None:
        action = make_hold_action(self.observation, "mock", 1)
        result = self.pipeline.apply(
            observation=self.observation,
            action=action,
            workspace_bounds=self.workspace_bounds,
            now_ms=100,
            e_stop_active=True,
        )
        self.assertTrue(result.hard_stop)
        self.assertEqual(result.rejection_reason, "e_stop_active")


if __name__ == "__main__":
    unittest.main()

