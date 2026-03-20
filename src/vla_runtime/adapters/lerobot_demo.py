"""Shipped demo policy bundle used by the LeRobot real-mode path."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class DemoLeRobotPredictor:
    """A tiny deterministic predictor that mimics a wrapped LeRobot policy."""

    def __init__(self, *, model_path: str, device: str, manifest: dict[str, Any]) -> None:
        self.model_path = Path(model_path)
        self.device = device
        self.manifest = manifest
        self.gain = float(manifest.get("gain", 0.02))

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = payload["state"]
        ee_pose = state["ee_pose"]
        task = payload["task"].lower()
        toward_cube = -0.012 if ee_pose[1] > -0.03 else 0.02
        upward = 0.012 if ee_pose[2] < 0.22 else 0.0
        toward_goal_x = self.gain if ee_pose[0] < 0.16 else 0.0
        toward_goal_y = self.gain if ee_pose[1] < 0.12 else 0.0
        closing = 1.0 if "pick" in task else 0.4
        return {
            "delta_xyz": [toward_goal_x, toward_cube + toward_goal_y, upward],
            "delta_rpy": [0.0, 0.0, 0.0],
            "gripper": closing,
            "source_policy": "lerobot-demo-bundle",
        }


def load_policy(*, model_path: str, device: str, manifest: dict[str, Any]) -> DemoLeRobotPredictor:
    return DemoLeRobotPredictor(model_path=model_path, device=device, manifest=manifest)

