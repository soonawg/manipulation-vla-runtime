"""Policy registry helpers."""

from __future__ import annotations

from typing import Callable

from vla_runtime.adapters.lerobot import LeRobotPolicyAdapter
from vla_runtime.adapters.mock import MockPolicyAdapter
from vla_runtime.adapters.openvla import OpenVLAAdapter
from vla_runtime.core.interfaces import PolicyAdapter


class PolicyRegistry:
    """Factory registry for model adapters."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[[], PolicyAdapter]] = {}

    def register(self, name: str, factory: Callable[[], PolicyAdapter]) -> None:
        self._factories[name] = factory

    def create(self, name: str, config: dict[str, object] | None = None) -> PolicyAdapter:
        if name not in self._factories:
            raise KeyError(f"Unknown policy adapter: {name}")
        policy = self._factories[name]()
        policy.load(config or {})
        return policy

    def available(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))


def build_default_registry() -> PolicyRegistry:
    registry = PolicyRegistry()
    registry.register("mock", MockPolicyAdapter)
    registry.register("lerobot", LeRobotPolicyAdapter)
    registry.register("openvla", OpenVLAAdapter)
    return registry

