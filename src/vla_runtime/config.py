"""Configuration loading and session construction helpers."""

from __future__ import annotations

import json
from importlib import import_module
import os
from pathlib import Path
from typing import Any, Callable

from vla_runtime.core.guards import GuardConfig, GuardrailPipeline
from vla_runtime.core.registry import build_default_registry
from vla_runtime.core.runtime import RuntimeConfig, RuntimeSession
from vla_runtime.integrations.dummy import DummyBackend
from vla_runtime.integrations.maniskill import ManiSkillBackend
from vla_runtime.integrations.ros2 import InMemoryTransport, ROS2RobotBackend


def _import_symbol(path: str) -> Any:
    module_name, _, symbol_name = path.partition(":")
    if not module_name or not symbol_name:
        raise ValueError(f"Import path must be formatted as 'module:attribute', got: {path}")
    module = import_module(module_name)
    return getattr(module, symbol_name)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML if PyYAML is available, otherwise accept JSON-in-YAML files."""

    config_path = Path(path)
    text = os.path.expandvars(config_path.read_text(encoding="utf-8"))

    try:
        import yaml  # type: ignore
    except ImportError:
        config = json.loads(text)
    else:
        config = yaml.safe_load(text)

    if isinstance(config, dict):
        config["__config_dir__"] = str(config_path.parent.resolve())
    return config


def _create_backend(backend_config: dict[str, Any]):
    backend_type = backend_config.get("type", "dummy")
    config = backend_config.get("config", {})

    if backend_type == "dummy":
        return DummyBackend(config=config)

    if backend_type == "maniskill":
        env_factory: Callable[..., Any] | None = None
        if "env_factory" in config:
            env_factory = _import_symbol(config["env_factory"])
        return ManiSkillBackend(
            env_id=config.get("env_id", "PickCube-v1"),
            task_instruction=config.get("task_instruction", "pick up the cube and place it on the goal"),
            workspace_bounds=tuple(config.get("workspace_bounds", ((-0.4, -0.4, 0.0), (0.4, 0.4, 0.5)))),
            env_factory=env_factory,
            env_kwargs=config.get("env_kwargs", {}),
            allow_builtin_fallback=bool(config.get("allow_builtin_fallback", True)),
            cpu_safe_mode=bool(config.get("cpu_safe_mode", False)),
        )

    if backend_type == "ros2":
        transport = None
        if "transport_factory" in config:
            transport = _import_symbol(config["transport_factory"])()
        if config.get("use_in_memory_transport"):
            transport = InMemoryTransport()
        return ROS2RobotBackend(
            transport=transport,
            workspace_bounds=tuple(config.get("workspace_bounds", ((-0.4, -0.4, 0.0), (0.4, 0.4, 0.5)))),
        )

    raise ValueError(f"Unsupported backend type: {backend_type}")


def create_session(config: dict[str, Any]) -> RuntimeSession:
    base_dir = Path(str(config.get("__config_dir__", ".")))
    registry = build_default_registry()

    policy_block = dict(config.get("policy", {}))
    policy_name = policy_block.get("type", "mock")
    policy_config = dict(policy_block.get("config", {}))
    if "model_path" in policy_config:
        model_path = Path(str(policy_config["model_path"]))
        if not model_path.is_absolute():
            policy_config["model_path"] = str((base_dir / model_path).resolve())
    policy = registry.create(policy_name, policy_config)

    backend = _create_backend(config.get("backend", {}))
    runtime_block = dict(config.get("runtime", {}))
    if "log_dir" in runtime_block:
        log_dir = Path(str(runtime_block["log_dir"]))
        if not log_dir.is_absolute():
            runtime_block["log_dir"] = str((base_dir / log_dir).resolve())
    runtime_config = RuntimeConfig(**runtime_block)
    guard_config = GuardConfig(**config.get("guardrails", {}))

    return RuntimeSession(
        backend=backend,
        policy=policy,
        registry=registry,
        runtime_config=runtime_config,
        guardrail_pipeline=GuardrailPipeline(guard_config),
    )
