"""LeRobot policy adapter with smoke-mode, bundle, and upstream loading paths."""

from __future__ import annotations

from importlib import import_module
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from vla_runtime.core.interfaces import PolicyAdapter
from vla_runtime.core.types import ActionCommand, Observation


def _load_symbol(path: str) -> Any:
    module_name, _, symbol_name = path.partition(":")
    if not module_name or not symbol_name:
        raise ValueError(f"Expected import path formatted as module:attribute, got {path}")
    module = import_module(module_name)
    return getattr(module, symbol_name)


def _load_manifest(model_path: Path) -> dict[str, Any]:
    candidates = []
    if model_path.is_file():
        candidates.append(model_path)
    else:
        candidates.extend(
            [
                model_path / "runtime_policy.json",
                model_path / "lerobot_runtime.json",
            ]
        )
    for candidate in candidates:
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"No runtime policy manifest found under {model_path}")


def _coerce_action(output: Any, default_policy: str) -> ActionCommand:
    if isinstance(output, ActionCommand):
        return output
    if isinstance(output, dict):
        return ActionCommand.from_mapping(
            {
                "delta_xyz": output.get("delta_xyz", [0.0, 0.0, 0.0]),
                "delta_rpy": output.get("delta_rpy", [0.0, 0.0, 0.0]),
                "gripper": output.get("gripper", 0.0),
                "source_policy": output.get("source_policy", default_policy),
                "latency_ms": output.get("latency_ms", 0.0),
                "sequence_id": output.get("sequence_id", 0),
            }
        )
    if isinstance(output, (list, tuple)):
        values = [float(value) for value in output]
        if len(values) < 7:
            raise TypeError("Sequence policy outputs must contain at least 7 values")
        return ActionCommand.from_mapping(
            {
                "delta_xyz": values[:3],
                "delta_rpy": values[3:6],
                "gripper": values[6],
                "source_policy": default_policy,
                "latency_ms": 0.0,
                "sequence_id": 0,
            }
        )
    raise TypeError("Policy output must be an ActionCommand or mapping")


def _to_uint8_image(image: Any) -> np.ndarray:
    array = np.asarray(image)
    if array.dtype.kind in {"f"}:
        max_value = float(array.max()) if array.size else 0.0
        if max_value <= 1.0:
            array = array * 255.0
    array = np.clip(array, 0, 255).astype(np.uint8, copy=False)
    return array


def _to_agent_pos(observation: Observation) -> np.ndarray:
    return np.asarray(
        [
            *observation.joint_positions,
            *observation.ee_pose,
            observation.gripper_state,
        ],
        dtype=np.float32,
    )


def _flatten_action_tensor(output: Any) -> list[float]:
    if hasattr(output, "detach"):
        output = output.detach()
    if hasattr(output, "to"):
        try:
            output = output.to("cpu")
        except Exception:
            pass
    if hasattr(output, "numpy"):
        output = output.numpy()
    array = np.asarray(output, dtype=np.float32)
    return array.reshape(-1).tolist()


class LeRobotPolicyAdapter(PolicyAdapter):
    name = "lerobot"

    def __init__(self) -> None:
        self._smoke_mode = True
        self._device = "cpu"
        self._model_path: Path | None = None
        self._entrypoint: str | None = None
        self._predict_method = "predict"
        self._predictor: Any = None
        self._action_scale = 0.02
        self._manifest: dict[str, Any] = {}
        self._loader_kind = "smoke"
        self._policy_cfg: Any = None
        self._preprocessor: Any = None
        self._postprocessor: Any = None
        self._predict_action_fn: Any = None
        self._device_obj: Any = None

    def load(self, config: dict[str, Any]) -> None:
        self._smoke_mode = bool(config.get("smoke_mode", True))
        self._device = str(config.get("device", "auto"))
        self._action_scale = float(config.get("action_scale", 0.02))
        if "model_path" in config:
            self._model_path = Path(str(config["model_path"])).expanduser().resolve()
        if "entrypoint" in config:
            self._entrypoint = str(config["entrypoint"])
        if "predict_method" in config:
            self._predict_method = str(config["predict_method"])
        if self._device == "auto":
            try:
                import torch  # type: ignore

                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self._device = "cpu"
        if not self._smoke_mode and self._model_path is None:
            raise ValueError("LeRobotPolicyAdapter requires model_path in non-smoke mode")

    def _warmup_bundle_predictor(self) -> None:
        assert self._model_path is not None
        self._manifest = _load_manifest(self._model_path)
        entrypoint = self._entrypoint or self._manifest.get("entrypoint")
        if not entrypoint:
            raise ValueError("LeRobot runtime manifest must define an entrypoint")
        self._predict_method = str(self._manifest.get("predict_method", self._predict_method))
        loader = _load_symbol(entrypoint)
        self._predictor = loader(
            model_path=str(self._model_path),
            device=self._device,
            manifest=dict(self._manifest),
        )
        self._loader_kind = "bundle"

    def _warmup_upstream_predictor(self) -> None:
        assert self._model_path is not None
        torch = import_module("torch")
        policies_module = import_module("lerobot.configs.policies")
        factory_module = import_module("lerobot.policies.factory")
        control_utils = import_module("lerobot.utils.control_utils")

        pre_trained_config = policies_module.PreTrainedConfig.from_pretrained(
            str(self._model_path),
            local_files_only=True,
        )
        pre_trained_config.pretrained_path = Path(self._model_path)
        pre_trained_config.device = self._device

        policy_cls = factory_module.get_policy_class(pre_trained_config.type)
        self._predictor = policy_cls.from_pretrained(
            pretrained_name_or_path=str(self._model_path),
            config=pre_trained_config,
            local_files_only=True,
        )
        self._preprocessor, self._postprocessor = factory_module.make_pre_post_processors(
            policy_cfg=pre_trained_config,
            pretrained_path=str(self._model_path),
        )
        self._predict_action_fn = control_utils.predict_action
        self._device_obj = torch.device(str(pre_trained_config.device))
        self._policy_cfg = pre_trained_config
        self._loader_kind = "upstream"

    def warmup(self) -> None:
        if self._smoke_mode:
            self._loader_kind = "smoke"
            return
        assert self._model_path is not None
        try:
            self._warmup_bundle_predictor()
            return
        except FileNotFoundError:
            self._warmup_upstream_predictor()

    def _build_bundle_payload(self, observation: Observation) -> dict[str, Any]:
        return {
            "task": observation.instruction,
            "observation": {
                "rgb_front": observation.rgb_front,
                "rgb_wrist": observation.rgb_wrist,
                "depth_front": observation.depth_front,
                "joint_positions": observation.joint_positions,
                "ee_pose": observation.ee_pose,
                "gripper_state": observation.gripper_state,
                "timestamp_ms": observation.timestamp_ms,
                "task_id": observation.task_id,
            },
            "images": {
                "front": observation.rgb_front,
                "wrist": observation.rgb_wrist,
                "depth_front": observation.depth_front,
            },
            "state": {
                "joint_positions": observation.joint_positions,
                "ee_pose": observation.ee_pose,
                "gripper_state": observation.gripper_state,
            },
            "meta": {
                "device": self._device,
                "policy": self.name,
                "task_id": observation.task_id,
            },
        }

    def _build_upstream_payload(self, observation: Observation) -> dict[str, Any]:
        return {
            "pixels": {
                "front": _to_uint8_image(observation.rgb_front),
            },
            "agent_pos": _to_agent_pos(observation),
            "task": observation.instruction,
        }

    def _invalid_output_action(self, observation: Observation) -> ActionCommand:
        return ActionCommand(
            delta_xyz=[0.0, 0.0, 0.0],
            delta_rpy=[0.0, 0.0, 0.0],
            gripper=float(observation.gripper_state),
            source_policy=f"{self.name}_invalid_output",
            latency_ms=0.0,
            sequence_id=0,
        )

    def _predict_bundle(self, observation: Observation) -> ActionCommand:
        assert self._predictor is not None
        payload = self._build_bundle_payload(observation)
        if callable(self._predictor):
            output = self._predictor(payload)
        elif hasattr(self._predictor, self._predict_method):
            output = getattr(self._predictor, self._predict_method)(payload)
        else:
            raise TypeError(
                f"Loaded LeRobot predictor must be callable or expose {self._predict_method}()"
            )
        return _coerce_action(output, self.name)

    def _predict_upstream(self, observation: Observation) -> ActionCommand:
        assert self._predictor is not None
        assert self._predict_action_fn is not None
        assert self._preprocessor is not None
        assert self._postprocessor is not None
        assert self._device_obj is not None

        payload = self._build_upstream_payload(observation)
        flat_observation = {
            "front_image": payload["pixels"]["front"],
            "agent_pos": payload["agent_pos"],
        }
        output = self._predict_action_fn(
            observation=flat_observation,
            policy=self._predictor,
            device=self._device_obj,
            preprocessor=self._preprocessor,
            postprocessor=self._postprocessor,
            use_amp=bool(getattr(self._policy_cfg, "use_amp", False)),
            task=payload["task"],
        )
        values = _flatten_action_tensor(output)
        if len(values) < 7 or not all(math.isfinite(value) for value in values[:7]):
            return self._invalid_output_action(observation)
        return ActionCommand.from_mapping(
            {
                "delta_xyz": values[:3],
                "delta_rpy": values[3:6],
                "gripper": values[6],
                "source_policy": self.name,
                "latency_ms": 0.0,
                "sequence_id": 0,
            }
        )

    def predict(self, observation: Observation) -> ActionCommand:
        if self._smoke_mode:
            return ActionCommand(
                delta_xyz=[self._action_scale, 0.0, self._action_scale / 2.0],
                delta_rpy=[0.0, 0.0, 0.0],
                gripper=1.0 if "pick" in observation.instruction.lower() else 0.0,
                source_policy=self.name,
                latency_ms=0.0,
                sequence_id=0,
            )

        try:
            if self._loader_kind == "bundle":
                return self._predict_bundle(observation)
            if self._loader_kind == "upstream":
                return self._predict_upstream(observation)
            raise RuntimeError("LeRobot predictor not warmed up")
        except Exception:
            return self._invalid_output_action(observation)

    def reset(self) -> None:
        if hasattr(self._predictor, "reset"):
            self._predictor.reset()

    def capabilities(self) -> dict[str, Any]:
        return {
            "supports_images": True,
            "supports_language": True,
            "device": self._device,
            "smoke_mode": self._smoke_mode,
            "mode": "smoke" if self._smoke_mode else "real",
            "loader_kind": self._loader_kind,
            "model_path": str(self._model_path) if self._model_path is not None else None,
            "predict_method": self._predict_method,
            "unused_optional_inputs": ["rgb_wrist", "depth_front"],
        }
