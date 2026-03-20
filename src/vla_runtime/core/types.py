"""Shared runtime schemas."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import math
from typing import Any


def _coerce_nested(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, tuple):
        return [_coerce_nested(item) for item in value]
    if isinstance(value, list):
        return [_coerce_nested(item) for item in value]
    return value


def stable_serialize(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def stable_hash(value: Any) -> str:
    return sha256(stable_serialize(value).encode("utf-8")).hexdigest()


def _require_finite_vector(name: str, values: list[float], expected_len: int) -> None:
    if len(values) != expected_len:
        raise ValueError(f"{name} must contain exactly {expected_len} elements")
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"{name} must contain finite numeric values")


@dataclass(slots=True)
class Observation:
    instruction: str
    rgb_front: Any
    joint_positions: list[float]
    ee_pose: list[float]
    gripper_state: float
    timestamp_ms: int
    rgb_wrist: Any | None = None
    depth_front: Any | None = None
    task_id: str | None = None

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "Observation":
        return cls(
            instruction=str(data["instruction"]),
            rgb_front=_coerce_nested(data["rgb_front"]),
            joint_positions=[float(v) for v in data["joint_positions"]],
            ee_pose=[float(v) for v in data["ee_pose"]],
            gripper_state=float(data["gripper_state"]),
            timestamp_ms=int(data["timestamp_ms"]),
            rgb_wrist=_coerce_nested(data.get("rgb_wrist")),
            depth_front=_coerce_nested(data.get("depth_front")),
            task_id=data.get("task_id"),
        )

    def validate(self) -> None:
        if not self.instruction.strip():
            raise ValueError("instruction must be a non-empty string")
        if not self.joint_positions:
            raise ValueError("joint_positions must be non-empty")
        if len(self.ee_pose) < 6:
            raise ValueError("ee_pose must contain at least 6 values")
        if not math.isfinite(self.gripper_state):
            raise ValueError("gripper_state must be finite")
        if self.timestamp_ms < 0:
            raise ValueError("timestamp_ms must be non-negative")
        if self.rgb_front is None:
            raise ValueError("rgb_front must be provided")
        if not all(math.isfinite(value) for value in self.joint_positions):
            raise ValueError("joint_positions must contain finite numeric values")
        if not all(math.isfinite(value) for value in self.ee_pose):
            raise ValueError("ee_pose must contain finite numeric values")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def observation_hash(self) -> str:
        return stable_hash(self.to_dict())


@dataclass(slots=True)
class ActionCommand:
    delta_xyz: list[float]
    delta_rpy: list[float]
    gripper: float
    source_policy: str
    latency_ms: float
    sequence_id: int

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "ActionCommand":
        return cls(
            delta_xyz=[float(v) for v in data["delta_xyz"]],
            delta_rpy=[float(v) for v in data["delta_rpy"]],
            gripper=float(data["gripper"]),
            source_policy=str(data["source_policy"]),
            latency_ms=float(data.get("latency_ms", 0.0)),
            sequence_id=int(data.get("sequence_id", 0)),
        )

    def validate(self) -> None:
        _require_finite_vector("delta_xyz", self.delta_xyz, 3)
        _require_finite_vector("delta_rpy", self.delta_rpy, 3)
        if not math.isfinite(self.gripper):
            raise ValueError("gripper must be finite")
        if not math.isfinite(self.latency_ms):
            raise ValueError("latency_ms must be finite")
        if not self.source_policy:
            raise ValueError("source_policy must be a non-empty string")
        if self.sequence_id < 0:
            raise ValueError("sequence_id must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def copy_with(self, **changes: Any) -> "ActionCommand":
        payload = self.to_dict()
        payload.update(changes)
        return ActionCommand.from_mapping(payload)


@dataclass(slots=True)
class RuntimeStatus:
    episode_id: str
    step_index: int
    active_policy: str
    control_hz: float
    policy_hz: float
    e_stop_active: bool = False
    last_rejection_reason: str | None = None
    last_inference_latency_ms: float = 0.0
    last_action_sequence_id: int = 0
    backend_name: str = "unknown"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

