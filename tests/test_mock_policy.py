from __future__ import annotations

import unittest

from vla_runtime.adapters.mock import MockPolicyAdapter
from vla_runtime.core.types import Observation


class MockPolicyTest(unittest.TestCase):
    def test_mock_policy_is_deterministic_after_reset(self) -> None:
        policy = MockPolicyAdapter()
        policy.load({"seed": 3, "action_scale": 0.01})
        policy.warmup()
        observation = Observation.from_mapping(
            {
                "instruction": "pick up the block",
                "rgb_front": [[[0, 0, 0]]],
                "joint_positions": [0, 0, 0, 0, 0, 0],
                "ee_pose": [0, 0, 0.1, 0, 0, 0],
                "gripper_state": 0.0,
                "timestamp_ms": 1,
            }
        )
        first = policy.predict(observation)
        policy.reset()
        second = policy.predict(observation)
        self.assertEqual(first.to_dict(), second.to_dict())


if __name__ == "__main__":
    unittest.main()

