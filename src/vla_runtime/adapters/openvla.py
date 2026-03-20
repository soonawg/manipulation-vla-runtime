"""OpenVLA adapter with dynamic predictor loading."""

from __future__ import annotations

from importlib import import_module
from typing import Any, Callable

from vla_runtime.core.interfaces import PolicyAdapter
from vla_runtime.core.types import ActionCommand, Observation


def _load_symbol(path: str) -> Any:
    module_name, _, symbol_name = path.partition(":")
    if not module_name or not symbol_name:
        raise ValueError(f"Expected import path formatted as module:attribute, got {path}")
    module = import_module(module_name)
    return getattr(module, symbol_name)


class OpenVLAAdapter(PolicyAdapter):
    name = "openvla"

    def __init__(self) -> None:
        self._smoke_mode = True
        self._device = "cpu"
        self._factory: Callable[..., Any] | None = None
        self._predictor: Any = None
        self._action_scale = 0.015

    def load(self, config: dict[str, Any]) -> None:
        self._smoke_mode = bool(config.get("smoke_mode", True))
        self._device = str(config.get("device", "auto"))
        self._action_scale = float(config.get("action_scale", 0.015))
        if "factory" in config:
            self._factory = _load_symbol(str(config["factory"]))
        if self._device == "auto":
            try:
                import torch  # type: ignore

                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self._device = "cpu"
        if not self._smoke_mode and self._factory is None:
            raise ValueError("OpenVLAAdapter requires a factory in non-smoke mode")

    def warmup(self) -> None:
        if self._smoke_mode:
            return
        assert self._factory is not None
        self._predictor = self._factory(device=self._device)

    def predict(self, observation: Observation) -> ActionCommand:
        if self._smoke_mode:
            return ActionCommand(
                delta_xyz=[0.0, self._action_scale, self._action_scale],
                delta_rpy=[0.0, 0.0, -self._action_scale],
                gripper=0.5,
                source_policy=self.name,
                latency_ms=0.0,
                sequence_id=0,
            )

        if self._predictor is None:
            raise RuntimeError("OpenVLA predictor not warmed up")
        payload = observation.to_dict()
        if callable(self._predictor):
            output = self._predictor(payload)
        elif hasattr(self._predictor, "predict_action"):
            output = self._predictor.predict_action(payload)
        elif hasattr(self._predictor, "predict"):
            output = self._predictor.predict(payload)
        else:
            raise TypeError("Loaded OpenVLA predictor must be callable or expose predict_action()/predict()")
        if isinstance(output, ActionCommand):
            return output
        if isinstance(output, dict):
            return ActionCommand.from_mapping(
                {
                    "delta_xyz": output.get("delta_xyz", [0.0, 0.0, 0.0]),
                    "delta_rpy": output.get("delta_rpy", [0.0, 0.0, 0.0]),
                    "gripper": output.get("gripper", 0.0),
                    "source_policy": output.get("source_policy", self.name),
                    "latency_ms": output.get("latency_ms", 0.0),
                    "sequence_id": output.get("sequence_id", 0),
                }
            )
        raise TypeError("Policy output must be an ActionCommand or mapping")

    def reset(self) -> None:
        if hasattr(self._predictor, "reset"):
            self._predictor.reset()

    def capabilities(self) -> dict[str, Any]:
        return {
            "supports_images": True,
            "supports_language": True,
            "device": self._device,
            "smoke_mode": self._smoke_mode,
        }

