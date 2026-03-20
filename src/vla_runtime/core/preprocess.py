"""Observation preprocessing and validation."""

from __future__ import annotations

from typing import Any

from vla_runtime.core.types import Observation


def _normalize_numeric_grid(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        if value and isinstance(value[0], list):
            return [_normalize_numeric_grid(item) for item in value]
        if value and isinstance(value[0], (int, float)):
            max_value = max(abs(float(item)) for item in value) if value else 1.0
            if max_value > 1.0:
                return [round(float(item) / 255.0, 6) for item in value]
            return [float(item) for item in value]
    return value


class ObservationPreprocessor:
    """Validates schema, normalizes images, and enforces monotonic timestamps."""

    def __init__(self) -> None:
        self._last_timestamp_ms: int | None = None

    def reset(self) -> None:
        self._last_timestamp_ms = None

    def process(self, raw_observation: Observation | dict[str, Any]) -> Observation:
        observation = (
            raw_observation
            if isinstance(raw_observation, Observation)
            else Observation.from_mapping(raw_observation)
        )
        observation.rgb_front = _normalize_numeric_grid(observation.rgb_front)
        observation.rgb_wrist = _normalize_numeric_grid(observation.rgb_wrist)
        observation.depth_front = _normalize_numeric_grid(observation.depth_front)
        observation.validate()
        if self._last_timestamp_ms is not None and observation.timestamp_ms <= self._last_timestamp_ms:
            raise ValueError("timestamp_ms must increase monotonically")
        self._last_timestamp_ms = observation.timestamp_ms
        return observation

