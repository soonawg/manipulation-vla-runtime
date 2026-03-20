"""Built-in simulator-style environments used for clean-environment demos."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


@dataclass(slots=True)
class _Vec2:
    x: float
    y: float


class PickCubeDemoEnv:
    """A tiny ManiSkill-shaped fallback for canonical pick-and-place demos."""

    def __init__(
        self,
        *,
        task_instruction: str,
        workspace_bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
        size: int = 64,
    ) -> None:
        self.task_instruction = task_instruction
        self.workspace_bounds = workspace_bounds
        self.size = size
        self.goal = _Vec2(0.18, 0.14)
        self.reset()

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        self.step_count = 0
        self.ee_pose = [0.0, -0.18, 0.18, 0.0, 0.0, 0.0]
        self.gripper = 0.0
        self.cube = _Vec2(-0.14, -0.02)
        self.cube_height = 0.04
        self.attached = False
        return self._observation(), {"env_id": "PickCube-v1"}

    def step(self, action: list[float]) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self.step_count += 1
        lower, upper = self.workspace_bounds
        for index in range(3):
            self.ee_pose[index] += float(action[index])
            self.ee_pose[index] = max(lower[index], min(upper[index], self.ee_pose[index]))
        for index in range(3):
            self.ee_pose[3 + index] += float(action[3 + index])
        self.gripper = max(0.0, min(1.0, float(action[-1])))

        planar_distance = math.dist([self.ee_pose[0], self.ee_pose[1]], [self.cube.x, self.cube.y])
        if self.gripper >= 0.5 and planar_distance < 0.06 and self.ee_pose[2] < 0.20:
            self.attached = True
        if self.gripper < 0.2:
            self.attached = False
        if self.attached:
            self.cube = _Vec2(self.ee_pose[0], self.ee_pose[1])
            self.cube_height = max(0.04, self.ee_pose[2] - 0.04)
        else:
            self.cube_height = max(0.04, self.cube_height - 0.015)

        reward = 1.0 if math.dist([self.cube.x, self.cube.y], [self.goal.x, self.goal.y]) < 0.07 else 0.0
        terminated = reward > 0 and not self.attached
        return self._observation(), reward, terminated, False, {"env_id": "PickCube-v1"}

    def _world_to_pixel(self, x: float, y: float) -> tuple[int, int]:
        lower, upper = self.workspace_bounds
        span_x = upper[0] - lower[0]
        span_y = upper[1] - lower[1]
        px = int((x - lower[0]) / span_x * (self.size - 1))
        py = int((y - lower[1]) / span_y * (self.size - 1))
        return px, self.size - 1 - py

    def _draw_square(
        self,
        frame: list[list[list[int]]],
        center_x: int,
        center_y: int,
        radius: int,
        color: tuple[int, int, int],
    ) -> None:
        for y in range(max(0, center_y - radius), min(self.size, center_y + radius + 1)):
            for x in range(max(0, center_x - radius), min(self.size, center_x + radius + 1)):
                frame[y][x] = [color[0], color[1], color[2]]

    def _render_front_rgb(self) -> list[list[list[int]]]:
        frame = [[[244, 242, 235] for _ in range(self.size)] for _ in range(self.size)]
        for y in range(self.size // 2, self.size):
            for x in range(self.size):
                frame[y][x] = [224, 219, 208]

        goal_x, goal_y = self._world_to_pixel(self.goal.x, self.goal.y)
        cube_x, cube_y = self._world_to_pixel(self.cube.x, self.cube.y)
        ee_x, ee_y = self._world_to_pixel(self.ee_pose[0], self.ee_pose[1])

        self._draw_square(frame, goal_x, goal_y, 6, (115, 180, 95))
        cube_color = (210, 80, 60) if not self.attached else (235, 150, 55)
        self._draw_square(frame, cube_x, cube_y, 4, cube_color)
        self._draw_square(frame, ee_x, ee_y, 3, (45, 50, 60))

        gripper_color = (55, 140, 200) if self.gripper >= 0.5 else (70, 70, 90)
        self._draw_square(frame, ee_x - 3, ee_y + 5, 1, gripper_color)
        self._draw_square(frame, ee_x + 3, ee_y + 5, 1, gripper_color)
        return frame

    def _observation(self) -> dict[str, Any]:
        return {
            "sensor_data": {
                "base_camera": {
                    "rgb": self._render_front_rgb(),
                }
            },
            "agent": {
                "qpos": [
                    self.ee_pose[0],
                    self.ee_pose[1],
                    self.ee_pose[2],
                    self.ee_pose[3],
                    self.ee_pose[4],
                    self.ee_pose[5],
                ]
            },
            "extra": {
                "tcp_pose": list(self.ee_pose),
                "gripper": self.gripper,
                "task_id": "PickCube-v1",
            },
        }


def create_pickcube_demo_env(
    *,
    env_id: str,
    task_instruction: str,
    workspace_bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
    **_: Any,
) -> PickCubeDemoEnv:
    if env_id != "PickCube-v1":
        raise ValueError(f"Built-in demo env only supports PickCube-v1, got: {env_id}")
    return PickCubeDemoEnv(
        task_instruction=task_instruction,
        workspace_bounds=workspace_bounds,
    )
