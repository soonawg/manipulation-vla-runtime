"""Abstract interfaces for policies and robot backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from vla_runtime.core.types import ActionCommand, Observation


class PolicyAdapter(ABC):
    """Unified interface for model adapters."""

    name = "policy"

    @abstractmethod
    def load(self, config: dict[str, Any]) -> None:
        raise NotImplementedError

    @abstractmethod
    def warmup(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def predict(self, observation: Observation) -> ActionCommand:
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def capabilities(self) -> dict[str, Any]:
        raise NotImplementedError


class RobotBackend(ABC):
    """Unified interface for simulator and robot integrations."""

    backend_name = "backend"

    @abstractmethod
    def connect(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def reset_episode(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def get_observation(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def apply_action(self, action: ActionCommand) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_workspace_bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        raise NotImplementedError

    @abstractmethod
    def emergency_stop(self) -> None:
        raise NotImplementedError

