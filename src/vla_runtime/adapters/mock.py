"""Deterministic mock policy for tests and smoke demos."""

from __future__ import annotations

import random
from typing import Any

from vla_runtime.core.interfaces import PolicyAdapter
from vla_runtime.core.types import ActionCommand, Observation


class MockPolicyAdapter(PolicyAdapter):
    name = "mock"

    def __init__(self) -> None:
        self._seed = 0
        self._scale = 0.01
        self._calls = 0

    def load(self, config: dict[str, Any]) -> None:
        self._seed = int(config.get("seed", 7))
        self._scale = float(config.get("action_scale", 0.01))

    def warmup(self) -> None:
        random.seed(self._seed)

    def predict(self, observation: Observation) -> ActionCommand:
        self._calls += 1
        anchor = sum(ord(char) for char in observation.instruction) + self._seed + self._calls
        x = ((anchor % 7) - 3) * self._scale
        y = (((anchor // 3) % 7) - 3) * self._scale
        z = 0.5 * self._scale
        yaw = (((anchor // 5) % 5) - 2) * self._scale
        gripper = 1.0 if "pick" in observation.instruction.lower() else 0.0
        return ActionCommand(
            delta_xyz=[x, y, z],
            delta_rpy=[0.0, 0.0, yaw],
            gripper=gripper,
            source_policy=self.name,
            latency_ms=0.0,
            sequence_id=0,
        )

    def reset(self) -> None:
        self._calls = 0

    def capabilities(self) -> dict[str, Any]:
        return {
            "supports_images": True,
            "supports_language": True,
            "deterministic": True,
        }

