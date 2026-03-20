"""Structured JSONL logging."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


class StructuredLogger:
    """Writes structured runtime events as JSON lines."""

    def __init__(self, log_dir: str | Path) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.log_dir / "events.jsonl"

    def log_event(self, event_type: str, payload: dict[str, Any]) -> None:
        record = {
            "event_type": event_type,
            "logged_at": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def log_step(
        self,
        *,
        episode_id: str,
        event_id: int,
        step_index: int,
        observation_hash: str,
        policy_name: str,
        inference_latency_ms: float,
        raw_action: dict[str, Any],
        guarded_action: dict[str, Any],
        rejection_reason: str | None,
    ) -> None:
        self.log_event(
            "step",
            {
                "episode_id": episode_id,
                "event_id": event_id,
                "step_index": step_index,
                "observation_hash": observation_hash,
                "policy_name": policy_name,
                "inference_latency_ms": inference_latency_ms,
                "raw_action": raw_action,
                "guarded_action": guarded_action,
                "rejection_reason": rejection_reason,
            },
        )

