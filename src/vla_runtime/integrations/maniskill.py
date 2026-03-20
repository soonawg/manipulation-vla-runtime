"""ManiSkill-compatible backend wrapper."""

from __future__ import annotations

from importlib import import_module
import time
from typing import Any, Callable
import numpy as np

from vla_runtime.core.interfaces import RobotBackend
from vla_runtime.core.types import ActionCommand
from vla_runtime.integrations.maniskill_cpu import mani_skill_cpu_safe_mode
from vla_runtime.integrations.demo_envs import PickCubeDemoEnv


def _find_value(tree: Any, *candidate_keys: str) -> Any:
    if isinstance(tree, dict):
        for key in candidate_keys:
            if key in tree:
                return tree[key]
        for value in tree.values():
            nested = _find_value(value, *candidate_keys)
            if nested is not None:
                return nested
    return None


def _close_env(env: Any) -> None:
    if hasattr(env, "close"):
        env.close()


def _pickcube_front_rgb(env_obs: dict[str, Any]) -> Any:
    sensor_data = env_obs.get("sensor_data", {})
    if isinstance(sensor_data, dict):
        base_camera = sensor_data.get("base_camera", {})
        if isinstance(base_camera, dict):
            for key in ("rgb", "image"):
                if key in base_camera:
                    return base_camera[key]
    return None


def _pickcube_joint_positions(env_obs: dict[str, Any]) -> Any:
    agent = env_obs.get("agent", {})
    if isinstance(agent, dict):
        for key in ("qpos", "joint_positions"):
            if key in agent:
                return agent[key]
    return None


def _pickcube_ee_pose(env_obs: dict[str, Any]) -> Any:
    extra = env_obs.get("extra", {})
    if isinstance(extra, dict):
        for key in ("tcp_pose", "ee_pose", "tool_pose"):
            if key in extra:
                return extra[key]
    return None


def _pickcube_gripper(env_obs: dict[str, Any]) -> Any:
    extra = env_obs.get("extra", {})
    if isinstance(extra, dict):
        for key in ("gripper", "gripper_state", "is_grasped"):
            if key in extra:
                return extra[key]
    return None


def _pickcube_task_id(env_obs: dict[str, Any]) -> Any:
    extra = env_obs.get("extra", {})
    if isinstance(extra, dict) and "task_id" in extra:
        return extra["task_id"]
    return env_obs.get("task_id")


def _squeeze_singleton_lists(value: Any) -> Any:
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


class ManiSkillBackend(RobotBackend):
    backend_name = "maniskill"

    def __init__(
        self,
        *,
        env_id: str,
        task_instruction: str,
        workspace_bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
        env_factory: Callable[..., Any] | None = None,
        env_kwargs: dict[str, Any] | None = None,
        allow_builtin_fallback: bool = True,
        cpu_safe_mode: bool = False,
    ) -> None:
        self.env_id = env_id
        self.task_instruction = task_instruction
        self._workspace_bounds = workspace_bounds
        self._env_factory = env_factory
        self._env_kwargs = env_kwargs or {}
        self._allow_builtin_fallback = allow_builtin_fallback
        self._cpu_safe_mode = cpu_safe_mode
        self._env: Any = None
        self._last_obs: Any = None
        self._joint_positions = [0.0] * 6
        self._ee_pose = [0.0, 0.0, 0.15, 0.0, 0.0, 0.0]
        self._gripper_state = 0.0
        self._backend_mode = "uninitialized"
        self._probe_ok = False
        self._fallback_reason: str | None = None
        self._failure_stage: str | None = None
        self._failure_repr: str | None = None

    def _should_allow_builtin_fallback(self) -> bool:
        return self._allow_builtin_fallback and self.env_id == "PickCube-v1"

    def _activate_builtin_demo(self, reason: str) -> None:
        if not self._should_allow_builtin_fallback():
            raise RuntimeError(reason)
        self._env = PickCubeDemoEnv(task_instruction=self.task_instruction, workspace_bounds=self._workspace_bounds)
        self._backend_mode = "builtin_demo"
        self._probe_ok = True
        self._fallback_reason = reason

    def _probe_env(self) -> None:
        assert self._env is not None
        with mani_skill_cpu_safe_mode(self._cpu_safe_mode):
            result = self._env.reset()
        self._last_obs = result[0] if isinstance(result, tuple) else result
        self._probe_ok = True
        self._fallback_reason = None
        self._failure_stage = None
        self._failure_repr = None

    def _record_connect_failure(self, *, stage: str, exc: Exception) -> None:
        self._backend_mode = "probe_failed"
        self._probe_ok = False
        self._failure_stage = stage
        self._failure_repr = repr(exc)
        self._fallback_reason = f"{stage}:{exc!r}"

    def connect(self) -> None:
        if self._env is not None:
            return
        if self._env_factory is not None:
            try:
                with mani_skill_cpu_safe_mode(self._cpu_safe_mode):
                    self._env = self._env_factory(
                        env_id=self.env_id,
                        task_instruction=self.task_instruction,
                        workspace_bounds=self._workspace_bounds,
                        **self._env_kwargs,
                    )
                self._backend_mode = "factory"
                self._probe_env()
            except Exception as exc:
                if self._env is not None:
                    _close_env(self._env)
                    self._env = None
                self._record_connect_failure(stage="env_factory_probe_failed", exc=exc)
                if self._should_allow_builtin_fallback():
                    self._activate_builtin_demo(self._fallback_reason or "env_factory_probe_failed")
                    return
                raise RuntimeError(
                    "ManiSkill backend requires a working ManiSkill env or an explicit env_factory"
                ) from exc
            return
        try:
            with mani_skill_cpu_safe_mode(self._cpu_safe_mode):
                import_module("mani_skill.envs")
                gymnasium = import_module("gymnasium")
                self._env = gymnasium.make(self.env_id, **self._env_kwargs)
            self._probe_env()
            self._backend_mode = "gymnasium"
            return
        except Exception as exc:
            if self._env is not None:
                _close_env(self._env)
                self._env = None
            self._record_connect_failure(stage="gymnasium_probe_failed", exc=exc)
            if self._should_allow_builtin_fallback():
                self._activate_builtin_demo(self._fallback_reason or "gymnasium_probe_failed")
                return
            raise RuntimeError(
                "ManiSkill backend requires a working ManiSkill env or an explicit env_factory"
            ) from exc

    def describe(self) -> dict[str, Any]:
        return {
            "env_id": self.env_id,
            "mode": self._backend_mode,
            "probe_ok": self._probe_ok,
            "fallback_reason": self._fallback_reason,
            "failure_stage": self._failure_stage,
            "failure_repr": self._failure_repr,
            "workspace_bounds": self._workspace_bounds,
            "cpu_safe_mode": self._cpu_safe_mode,
        }

    @staticmethod
    def _coerce_array(value: Any) -> Any:
        if hasattr(value, "tolist"):
            return value.tolist()
        if isinstance(value, tuple):
            return [ManiSkillBackend._coerce_array(item) for item in value]
        if isinstance(value, list):
            return [ManiSkillBackend._coerce_array(item) for item in value]
        return value

    def _to_observation(self, env_obs: Any) -> dict[str, Any]:
        if env_obs is None:
            env_obs = {}
        if not isinstance(env_obs, dict):
            env_obs = {"raw": env_obs}

        rgb_front = None
        joint_positions = None
        ee_pose = None
        gripper_state = None
        task_id = None

        if self.env_id == "PickCube-v1":
            rgb_front = _pickcube_front_rgb(env_obs)
            joint_positions = _pickcube_joint_positions(env_obs)
            ee_pose = _pickcube_ee_pose(env_obs)
            gripper_state = _pickcube_gripper(env_obs)
            task_id = _pickcube_task_id(env_obs)

        if rgb_front is None:
            rgb_front = _find_value(
                env_obs,
                "rgb_front",
                "base_camera_rgb",
                "rgb",
                "image",
            )
            if isinstance(rgb_front, dict):
                rgb_front = _find_value(rgb_front, "front", "base_camera", "rgb")
            sensor_data = env_obs.get("sensor_data") if isinstance(env_obs, dict) else None
            if rgb_front is None and isinstance(sensor_data, dict):
                rgb_front = _find_value(sensor_data, "base_camera", "rgb", "image")
            if isinstance(rgb_front, dict):
                rgb_front = _find_value(rgb_front, "rgb")

        if joint_positions is None:
            joint_positions = _find_value(env_obs, "joint_positions", "qpos") or self._joint_positions
        if ee_pose is None:
            ee_pose = _find_value(env_obs, "ee_pose", "tcp_pose", "tool_pose") or self._ee_pose
        if gripper_state is None:
            gripper_state = _find_value(env_obs, "gripper_state", "gripper")
        if gripper_state is None:
            gripper_state = self._gripper_state
        if task_id is None:
            task_id = _find_value(env_obs, "task_id") or self.env_id

        joint_positions = self._coerce_array(joint_positions)
        ee_pose = self._coerce_array(ee_pose)
        rgb_front = self._coerce_array(rgb_front)
        gripper_state = self._coerce_array(gripper_state)

        joint_positions = _squeeze_singleton_lists(joint_positions)
        ee_pose = _squeeze_singleton_lists(ee_pose)
        gripper_state = _squeeze_singleton_lists(gripper_state)

        self._joint_positions = list(joint_positions)
        self._ee_pose = list(ee_pose)
        self._gripper_state = float(gripper_state)

        return {
            "instruction": self.task_instruction,
            "rgb_front": rgb_front or [[[0, 0, 0]]],
            "joint_positions": self._joint_positions,
            "ee_pose": self._ee_pose,
            "gripper_state": self._gripper_state,
            "timestamp_ms": int(time.time() * 1000),
            "task_id": task_id,
        }

    def reset_episode(self) -> dict[str, Any]:
        if self._env is None:
            raise RuntimeError("Backend not connected")
        with mani_skill_cpu_safe_mode(self._cpu_safe_mode):
            result = self._env.reset()
        if isinstance(result, tuple):
            self._last_obs = result[0]
        else:
            self._last_obs = result
        return self._to_observation(self._last_obs)

    def get_observation(self) -> dict[str, Any]:
        return self._to_observation(self._last_obs)

    def apply_action(self, action: ActionCommand) -> None:
        if self._env is None:
            raise RuntimeError("Backend not connected")
        env_action = np.asarray(action.delta_xyz + action.delta_rpy + [action.gripper], dtype=np.float32)
        step_result = self._env.step(env_action)
        if isinstance(step_result, tuple):
            self._last_obs = step_result[0]
        else:
            self._last_obs = step_result

    def get_workspace_bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return self._workspace_bounds

    def emergency_stop(self) -> None:
        self._gripper_state = max(0.0, min(1.0, self._gripper_state))
