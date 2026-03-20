"""Async runtime session implementation."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import dataclass
import time
from pathlib import Path
from typing import Any, Callable

from vla_runtime.core.guards import GuardrailPipeline, make_hold_action
from vla_runtime.core.interfaces import PolicyAdapter, RobotBackend
from vla_runtime.core.logging import StructuredLogger
from vla_runtime.core.preprocess import ObservationPreprocessor
from vla_runtime.core.registry import PolicyRegistry
from vla_runtime.core.replay import ReplayWriter
from vla_runtime.core.types import ActionCommand, RuntimeStatus


@dataclass(slots=True)
class RuntimeConfig:
    control_hz: float = 20.0
    policy_hz: float = 5.0
    policy_timeout_ms: int = 250
    max_steps: int = 100
    log_dir: str = "artifacts/latest"


class RuntimeSession:
    """Owns the async execution loop and public SDK surface."""

    def __init__(
        self,
        *,
        backend: RobotBackend,
        policy: PolicyAdapter,
        runtime_config: RuntimeConfig | None = None,
        guardrail_pipeline: GuardrailPipeline | None = None,
        registry: PolicyRegistry | None = None,
        preprocessor: ObservationPreprocessor | None = None,
    ) -> None:
        self.backend = backend
        self.policy = policy
        self.registry = registry
        self.runtime_config = runtime_config or RuntimeConfig()
        self.guardrail_pipeline = guardrail_pipeline or GuardrailPipeline()
        self.preprocessor = preprocessor or ObservationPreprocessor()
        self.logger = StructuredLogger(self.runtime_config.log_dir)
        self.replay_writer = ReplayWriter(Path(self.runtime_config.log_dir) / "replay")
        self._status_listeners: list[Callable[[RuntimeStatus], None]] = []
        self._connected = False
        self._e_stop_active = False
        self._reset_requested = False
        self._sequence_id = 0
        self._event_id = 0
        self._current_status = RuntimeStatus(
            episode_id="",
            step_index=0,
            active_policy=self.policy.name,
            control_hz=self.runtime_config.control_hz,
            policy_hz=self.runtime_config.policy_hz,
            backend_name=self.backend.backend_name,
        )

    def _backend_status(self) -> dict[str, Any]:
        describe = getattr(self.backend, "describe", None)
        if callable(describe):
            details = describe()
            if isinstance(details, dict):
                return details
        return {}

    def build_failure_payload(self, *, stage: str, exc: Exception) -> dict[str, Any]:
        backend_status = self._backend_status()
        failure_repr = str(backend_status.get("failure_repr") or repr(exc))
        self._current_status.extra = {
            **backend_status,
            "failure_stage": stage,
            "failure_repr": failure_repr,
        }
        return {
            "ok": False,
            "failure_stage": stage,
            "failure_repr": failure_repr,
            "backend_name": self.backend.backend_name,
            "backend_status": backend_status,
        }

    def add_status_listener(self, listener: Callable[[RuntimeStatus], None]) -> None:
        self._status_listeners.append(listener)

    def trigger_e_stop(self) -> None:
        self._e_stop_active = True

    def clear_e_stop(self) -> None:
        self._e_stop_active = False

    def request_reset(self) -> None:
        self._reset_requested = True

    def set_policy(self, name: str, config: dict[str, Any] | None = None) -> None:
        if self.registry is None:
            raise RuntimeError("No policy registry available for hot-swap")
        self.policy.reset()
        self.policy = self.registry.create(name, config or {})
        self.policy.warmup()
        self._current_status.active_policy = self.policy.name

    async def initialize(self) -> None:
        if not self._connected:
            try:
                self.backend.connect()
            except Exception as exc:
                backend_status = self._backend_status()
                self.logger.log_event(
                    "backend_connect_failed",
                    {
                        "backend_name": self.backend.backend_name,
                        "backend_status": backend_status,
                        "policy_name": self.policy.name,
                        "failure_stage": "backend_connect",
                        "failure_repr": str(backend_status.get("failure_repr") or repr(exc)),
                    },
                )
                raise
            self.policy.warmup()
            self._current_status.extra = self._backend_status()
            self.logger.log_event(
                "backend_initialized",
                {
                    "backend_name": self.backend.backend_name,
                    "backend_status": self._backend_status(),
                    "policy_name": self.policy.name,
                },
            )
            self._connected = True

    def _next_sequence(self) -> int:
        self._sequence_id += 1
        return self._sequence_id

    def _next_event_id(self) -> int:
        self._event_id += 1
        return self._event_id

    def _emit_status(self) -> None:
        for listener in self._status_listeners:
            listener(self._current_status)

    async def _predict(self, observation, executor: ThreadPoolExecutor) -> ActionCommand:
        start = time.perf_counter()
        loop = asyncio.get_running_loop()
        action = await loop.run_in_executor(executor, self.policy.predict, observation)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return action.copy_with(latency_ms=latency_ms)

    async def run_episode(self, max_steps: int | None = None) -> RuntimeStatus:
        await self.initialize()
        self.preprocessor.reset()
        self.policy.reset()
        self.backend.reset_episode()

        max_steps = max_steps or self.runtime_config.max_steps
        control_period = 1.0 / self.runtime_config.control_hz
        policy_period = 1.0 / self.runtime_config.policy_hz
        episode_id = f"episode-{int(time.time() * 1000)}"
        self._current_status = RuntimeStatus(
            episode_id=episode_id,
            step_index=0,
            active_policy=self.policy.name,
            control_hz=self.runtime_config.control_hz,
            policy_hz=self.runtime_config.policy_hz,
            backend_name=self.backend.backend_name,
            extra=self._backend_status(),
        )
        self.logger.log_event(
            "episode_started",
            {
                "episode_id": episode_id,
                "backend_name": self.backend.backend_name,
                "backend_status": self._backend_status(),
                "policy_name": self.policy.name,
            },
        )

        last_policy_request = 0.0
        latest_policy_action: ActionCommand | None = None
        previous_action: ActionCommand | None = None
        last_latency_ms = 0.0
        inference_task: asyncio.Task[ActionCommand] | None = None
        inference_started = 0.0
        timeout_consumed = False
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vla-policy")

        try:
            for step_index in range(max_steps):
                loop_started = time.perf_counter()
                self._current_status.step_index = step_index

                if self._reset_requested:
                    self.backend.reset_episode()
                    self.policy.reset()
                    self.preprocessor.reset()
                    latest_policy_action = None
                    previous_action = None
                    self._reset_requested = False

                raw_observation = self.backend.get_observation()
                try:
                    observation = self.preprocessor.process(raw_observation)
                except ValueError as exc:
                    self.backend.emergency_stop()
                    self._current_status.last_rejection_reason = f"invalid_observation:{exc}"
                    self.logger.log_event(
                        "invalid_observation",
                        {
                            "episode_id": episode_id,
                            "step_index": step_index,
                            "reason": str(exc),
                        },
                    )
                    break
                now_ms = int(time.time() * 1000)

                if inference_task is not None and inference_task.done():
                    try:
                        latest_policy_action = inference_task.result()
                        last_latency_ms = latest_policy_action.latency_ms
                    except Exception as exc:  # pragma: no cover - defensive path
                        latest_policy_action = None
                        last_latency_ms = 0.0
                        self.logger.log_event(
                            "policy_error",
                            {
                                "episode_id": episode_id,
                                "step_index": step_index,
                                "reason": repr(exc),
                            },
                        )
                    inference_task = None
                    timeout_consumed = False

                now = time.perf_counter()
                if inference_task is None and (now - last_policy_request) >= policy_period:
                    inference_task = asyncio.create_task(self._predict(observation, executor))
                    inference_started = now
                    last_policy_request = now
                    timeout_consumed = False

                rejection_reason = None
                if (
                    inference_task is not None
                    and not inference_task.done()
                    and (time.perf_counter() - inference_started) * 1000.0 > self.runtime_config.policy_timeout_ms
                ):
                    timeout_consumed = True
                    rejection_reason = "policy_timeout"
                    raw_action = make_hold_action(
                        observation=observation,
                        source_policy=self.policy.name,
                        sequence_id=self._next_sequence(),
                        latency_ms=(time.perf_counter() - inference_started) * 1000.0,
                        previous_action=previous_action,
                    )
                elif latest_policy_action is None:
                    rejection_reason = "waiting_for_policy"
                    raw_action = make_hold_action(
                        observation=observation,
                        source_policy="runtime_hold",
                        sequence_id=self._next_sequence(),
                        previous_action=previous_action,
                    )
                else:
                    raw_action = latest_policy_action.copy_with(sequence_id=self._next_sequence())

                if rejection_reason is None and raw_action.source_policy.endswith("_invalid_output"):
                    rejection_reason = "invalid_policy_output"

                try:
                    guard_result = self.guardrail_pipeline.apply(
                        observation=observation,
                        action=raw_action,
                        workspace_bounds=self.backend.get_workspace_bounds(),
                        now_ms=now_ms,
                        e_stop_active=self._e_stop_active,
                        previous_action=previous_action,
                    )
                    effective_rejection = guard_result.rejection_reason or rejection_reason
                except ValueError as exc:
                    effective_rejection = f"invalid_action:{exc}"
                    guard_result = self.guardrail_pipeline.apply(
                        observation=observation,
                        action=make_hold_action(
                            observation=observation,
                            source_policy="runtime_invalid_action",
                            sequence_id=raw_action.sequence_id,
                            previous_action=previous_action,
                        ),
                        workspace_bounds=self.backend.get_workspace_bounds(),
                        now_ms=now_ms,
                        e_stop_active=self._e_stop_active,
                        previous_action=previous_action,
                    )
                    self.logger.log_event(
                        "invalid_action",
                        {
                            "episode_id": episode_id,
                            "step_index": step_index,
                            "reason": str(exc),
                        },
                    )
                if guard_result.hard_stop:
                    self.backend.emergency_stop()
                else:
                    self.backend.apply_action(guard_result.action)
                    previous_action = guard_result.action

                event_id = self._next_event_id()
                self.logger.log_step(
                    episode_id=episode_id,
                    event_id=event_id,
                    step_index=step_index,
                    observation_hash=observation.observation_hash(),
                    policy_name=self.policy.name,
                    inference_latency_ms=last_latency_ms,
                    raw_action=raw_action.to_dict(),
                    guarded_action=guard_result.action.to_dict(),
                    rejection_reason=effective_rejection,
                )
                self.replay_writer.write_step(
                    episode_id=episode_id,
                    event_id=event_id,
                    step_index=step_index,
                    observation=observation,
                    raw_action=raw_action,
                    guarded_action=guard_result.action,
                    rejection_reason=effective_rejection,
                )

                self._current_status.last_rejection_reason = effective_rejection
                self._current_status.last_inference_latency_ms = last_latency_ms
                self._current_status.last_action_sequence_id = guard_result.action.sequence_id
                self._current_status.e_stop_active = self._e_stop_active
                self._current_status.extra = {
                    **self._backend_status(),
                    "timeout_active": timeout_consumed,
                    "event_id": event_id,
                }
                self._emit_status()

                elapsed = time.perf_counter() - loop_started
                remaining = control_period - elapsed
                if remaining > 0:
                    await asyncio.sleep(remaining)
        finally:
            if inference_task is not None and not inference_task.done():
                inference_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await inference_task
            executor.shutdown(wait=False, cancel_futures=True)
        return self._current_status
