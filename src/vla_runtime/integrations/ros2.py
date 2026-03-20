"""ROS2-compatible transport and bridge abstractions."""

from __future__ import annotations

import copy
import queue
import time
from typing import Any, Callable, Protocol, runtime_checkable

from vla_runtime.core.interfaces import RobotBackend
from vla_runtime.core.types import ActionCommand, RuntimeStatus

ROS2_TOPICS = {
    "action_cmd": "/vla/action_cmd",
    "status": "/vla/status",
    "e_stop": "/vla/e_stop",
}

ROS2_SERVICES = {
    "reset_episode": "/vla/reset_episode",
    "set_policy": "/vla/set_policy",
}


@runtime_checkable
class ROS2Transport(Protocol):
    """Transport contract shared by the in-memory bridge and future ROS2 wrappers."""

    def publish(self, topic: str, payload: dict[str, Any]) -> None:
        ...

    def subscribe(self, topic: str, callback: Callable[[dict[str, Any]], None]) -> None:
        ...

    def register_service(self, service: str, callback: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        ...

    def call_service(self, service: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        ...


class InMemoryTransport:
    """A tiny transport used to test ROS2-facing behavior without ROS2 installed."""

    def __init__(self) -> None:
        self.topics: dict[str, list[dict[str, Any]]] = {}
        self.services: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}
        self.state: dict[str, Any] = {
            "observation": None,
            "workspace_bounds": ((-0.5, -0.5, 0.0), (0.5, 0.5, 0.6)),
            "e_stop_active": False,
            "applied_actions": [],
        }
        self._subscriptions: dict[str, list[Callable[[dict[str, Any]], None]]] = {}

    def publish(self, topic: str, payload: dict[str, Any]) -> None:
        message = copy.deepcopy(payload)
        self.topics.setdefault(topic, []).append(message)
        for callback in self._subscriptions.get(topic, []):
            callback(copy.deepcopy(message))

    def subscribe(self, topic: str, callback: Callable[[dict[str, Any]], None]) -> None:
        self._subscriptions.setdefault(topic, []).append(callback)

    def register_service(self, service: str, callback: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        self.services[service] = callback

    def call_service(self, service: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        if service not in self.services:
            raise KeyError(f"Service not registered: {service}")
        return self.services[service](payload or {})


class ROS2RobotBackend(RobotBackend):
    backend_name = "ros2"

    def __init__(
        self,
        *,
        transport: InMemoryTransport | None = None,
        workspace_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
    ) -> None:
        self.transport = transport
        self._workspace_bounds = workspace_bounds or ((-0.5, -0.5, 0.0), (0.5, 0.5, 0.6))
        self._connected = False

    def connect(self) -> None:
        if self.transport is None:
            raise RuntimeError(
                "ROS2RobotBackend requires an explicit transport. "
                "Bind a real ROS2 transport in production or use InMemoryTransport in tests."
            )
        self._connected = True

    def reset_episode(self) -> dict[str, Any]:
        if self.transport is None:
            raise RuntimeError("ROS2 transport not configured")
        response = self.transport.call_service(ROS2_SERVICES["reset_episode"], {})
        return response["observation"]

    def get_observation(self) -> dict[str, Any]:
        if self.transport is None:
            raise RuntimeError("ROS2 transport not configured")
        observation = self.transport.state.get("observation")
        if observation is None:
            raise RuntimeError("No observation available on ROS2 transport")
        return copy.deepcopy(observation)

    def apply_action(self, action: ActionCommand) -> None:
        if self.transport is None:
            raise RuntimeError("ROS2 transport not configured")
        self.transport.state.setdefault("applied_actions", []).append(action.to_dict())
        self.transport.publish(ROS2_TOPICS["action_cmd"], action.to_dict())

    def get_workspace_bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        if self.transport is None:
            return self._workspace_bounds
        return tuple(self.transport.state.get("workspace_bounds", self._workspace_bounds))

    def emergency_stop(self) -> None:
        if self.transport is None:
            raise RuntimeError("ROS2 transport not configured")
        self.transport.state["e_stop_active"] = True
        self.transport.publish(ROS2_TOPICS["e_stop"], {"active": True, "timestamp_ms": int(time.time() * 1000)})


class ROS2RuntimeBridge:
    """Publishes runtime state and exposes hot-swap/reset services over a transport."""

    def __init__(self, runtime, transport: InMemoryTransport) -> None:
        self.runtime = runtime
        self.transport = transport
        self._status_queue: "queue.Queue[dict[str, Any]]" = queue.Queue()

    def start(self) -> None:
        self.transport.register_service(ROS2_SERVICES["reset_episode"], self._handle_reset)
        self.transport.register_service(ROS2_SERVICES["set_policy"], self._handle_set_policy)
        self.transport.subscribe(ROS2_TOPICS["e_stop"], self._handle_e_stop)
        self.runtime.add_status_listener(self.publish_status)

    def publish_status(self, status: RuntimeStatus) -> None:
        payload = status.to_dict()
        self._status_queue.put(payload)
        self.transport.publish(ROS2_TOPICS["status"], payload)

    def _handle_reset(self, _: dict[str, Any]) -> dict[str, Any]:
        self.runtime.request_reset()
        return {"ok": True, "observation": self.transport.state.get("observation")}

    def _handle_set_policy(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = payload.get("name")
        config = payload.get("config", {})
        if not name:
            return {"ok": False, "error": "missing policy name"}
        self.runtime.set_policy(name, config)
        return {"ok": True, "active_policy": name}

    def _handle_e_stop(self, payload: dict[str, Any]) -> None:
        if payload.get("active", True):
            self.runtime.trigger_e_stop()
        else:
            self.runtime.clear_e_stop()
