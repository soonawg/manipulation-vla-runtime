"""A simple backend used for unit tests and local smoke runs."""

from __future__ import annotations

import time
from typing import Any

from vla_runtime.core.interfaces import RobotBackend
from vla_runtime.core.types import ActionCommand


class DummyBackend(RobotBackend):
    backend_name = "dummy"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        self._workspace_bounds = tuple(
            self.config.get("workspace_bounds", ((-0.5, -0.5, 0.0), (0.5, 0.5, 0.6)))
        )
        self._instruction = self.config.get("instruction", "pick and place the cube")
        self._position = [0.0, 0.0, 0.15]
        self._orientation = [0.0, 0.0, 0.0]
        self._joint_positions = [0.0] * 6
        self._gripper = 0.0
        self._connected = False
        self.applied_actions: list[ActionCommand] = []

    def connect(self) -> None:
        self._connected = True

    def reset_episode(self) -> dict[str, Any]:
        self._position = [0.0, 0.0, 0.15]
        self._orientation = [0.0, 0.0, 0.0]
        self._gripper = 0.0
        self.applied_actions.clear()
        return self.get_observation()

    def get_observation(self) -> dict[str, Any]:
        return {
            "instruction": self._instruction,
            "rgb_front": [[[0, 0, 0], [255, 255, 255]]],
            "joint_positions": self._joint_positions,
            "ee_pose": self._position + self._orientation,
            "gripper_state": self._gripper,
            "timestamp_ms": int(time.time() * 1000),
            "task_id": self.config.get("task_id", "dummy-pick-place"),
        }

    def apply_action(self, action: ActionCommand) -> None:
        self.applied_actions.append(action)
        self._position = [position + delta for position, delta in zip(self._position, action.delta_xyz)]
        self._orientation = [angle + delta for angle, delta in zip(self._orientation, action.delta_rpy)]
        self._gripper = action.gripper

    def get_workspace_bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return self._workspace_bounds

    def emergency_stop(self) -> None:
        self._gripper = max(0.0, min(1.0, self._gripper))

