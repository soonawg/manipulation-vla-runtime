"""Guardrails applied before actions reach a backend."""

from __future__ import annotations

from dataclasses import dataclass
import math

from vla_runtime.core.types import ActionCommand, Observation


@dataclass(slots=True)
class GuardConfig:
    max_delta_xyz: float = 0.05
    max_delta_rpy: float = 0.3
    gripper_min: float = 0.0
    gripper_max: float = 1.0
    stale_after_ms: int = 250


@dataclass(slots=True)
class GuardResult:
    action: ActionCommand
    rejection_reason: str | None = None
    hard_stop: bool = False
    clamped: bool = False


def make_hold_action(
    observation: Observation,
    source_policy: str,
    sequence_id: int,
    latency_ms: float = 0.0,
    previous_action: ActionCommand | None = None,
) -> ActionCommand:
    gripper = previous_action.gripper if previous_action is not None else observation.gripper_state
    return ActionCommand(
        delta_xyz=[0.0, 0.0, 0.0],
        delta_rpy=[0.0, 0.0, 0.0],
        gripper=float(gripper),
        source_policy=source_policy,
        latency_ms=float(latency_ms),
        sequence_id=sequence_id,
    )


class GuardrailPipeline:
    """Applies safety checks, clamps, and fallback behavior to actions."""

    def __init__(self, config: GuardConfig | None = None) -> None:
        self.config = config or GuardConfig()

    def apply(
        self,
        observation: Observation,
        action: ActionCommand,
        workspace_bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
        *,
        now_ms: int,
        e_stop_active: bool = False,
        previous_action: ActionCommand | None = None,
    ) -> GuardResult:
        if e_stop_active:
            return GuardResult(
                action=make_hold_action(
                    observation=observation,
                    source_policy="e_stop",
                    sequence_id=action.sequence_id,
                    latency_ms=action.latency_ms,
                    previous_action=previous_action,
                ),
                rejection_reason="e_stop_active",
                hard_stop=True,
            )

        if now_ms - observation.timestamp_ms > self.config.stale_after_ms:
            return GuardResult(
                action=make_hold_action(
                    observation=observation,
                    source_policy=action.source_policy,
                    sequence_id=action.sequence_id,
                    latency_ms=action.latency_ms,
                    previous_action=previous_action,
                ),
                rejection_reason="stale_observation",
            )

        action.validate()

        clamped = False
        delta_xyz = list(action.delta_xyz)
        delta_rpy = list(action.delta_rpy)

        for index, value in enumerate(delta_xyz):
            if not math.isfinite(value):
                raise ValueError("delta_xyz must be finite")
            limited = max(-self.config.max_delta_xyz, min(self.config.max_delta_xyz, value))
            clamped = clamped or limited != value
            delta_xyz[index] = limited

        for index, value in enumerate(delta_rpy):
            limited = max(-self.config.max_delta_rpy, min(self.config.max_delta_rpy, value))
            clamped = clamped or limited != value
            delta_rpy[index] = limited

        current_position = observation.ee_pose[:3]
        lower, upper = workspace_bounds
        for index in range(3):
            projected = current_position[index] + delta_xyz[index]
            if projected < lower[index]:
                delta_xyz[index] = lower[index] - current_position[index]
                clamped = True
            if projected > upper[index]:
                delta_xyz[index] = upper[index] - current_position[index]
                clamped = True

        gripper = max(self.config.gripper_min, min(self.config.gripper_max, action.gripper))
        clamped = clamped or gripper != action.gripper

        guarded_action = action.copy_with(
            delta_xyz=delta_xyz,
            delta_rpy=delta_rpy,
            gripper=gripper,
        )
        rejection_reason = "clamped_to_guardrails" if clamped else None
        return GuardResult(action=guarded_action, rejection_reason=rejection_reason, clamped=clamped)

