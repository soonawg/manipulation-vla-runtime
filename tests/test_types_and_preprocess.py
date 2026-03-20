from __future__ import annotations

import unittest

from vla_runtime.core.preprocess import ObservationPreprocessor
from vla_runtime.core.types import ActionCommand, Observation


class TypesAndPreprocessTest(unittest.TestCase):
    def test_observation_validation_and_hash(self) -> None:
        observation = Observation.from_mapping(
            {
                "instruction": "pick up the cube",
                "rgb_front": [[[0, 127, 255]]],
                "joint_positions": [0, 1, 2, 3, 4, 5],
                "ee_pose": [0, 0, 0.2, 0, 0, 0],
                "gripper_state": 0.1,
                "timestamp_ms": 1,
            }
        )
        observation.validate()
        self.assertEqual(len(observation.observation_hash()), 64)

    def test_preprocessor_normalizes_and_checks_monotonic_timestamps(self) -> None:
        preprocessor = ObservationPreprocessor()
        first = preprocessor.process(
            {
                "instruction": "pick",
                "rgb_front": [[[0, 255, 128]]],
                "joint_positions": [0, 0, 0, 0, 0, 0],
                "ee_pose": [0, 0, 0.1, 0, 0, 0],
                "gripper_state": 0.0,
                "timestamp_ms": 10,
            }
        )
        self.assertEqual(first.rgb_front[0][0][1], 1.0)
        with self.assertRaises(ValueError):
            preprocessor.process(
                {
                    "instruction": "pick",
                    "rgb_front": [[[0, 255, 128]]],
                    "joint_positions": [0, 0, 0, 0, 0, 0],
                    "ee_pose": [0, 0, 0.1, 0, 0, 0],
                    "gripper_state": 0.0,
                    "timestamp_ms": 10,
                }
            )

    def test_action_command_validation(self) -> None:
        action = ActionCommand.from_mapping(
            {
                "delta_xyz": [0.01, 0.0, 0.02],
                "delta_rpy": [0.0, 0.0, 0.1],
                "gripper": 0.5,
                "source_policy": "mock",
                "latency_ms": 1.0,
                "sequence_id": 1,
            }
        )
        action.validate()


if __name__ == "__main__":
    unittest.main()

