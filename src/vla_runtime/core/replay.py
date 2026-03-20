"""Replay metadata and frame storage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from vla_runtime.core.types import ActionCommand, Observation


class ReplayWriter:
    """Stores replay metadata as JSONL plus detached frame files."""

    def __init__(self, log_dir: str | Path) -> None:
        self.root = Path(log_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.frames_dir = self.root / "frames"
        self.frames_dir.mkdir(exist_ok=True)
        self.index_path = self.root / "replay.jsonl"

    def _write_frame(self, stem: str, payload: Any) -> str | None:
        if payload is None:
            return None
        frame_path = self.frames_dir / f"{stem}.json"
        frame_path.write_text(json.dumps(payload), encoding="utf-8")
        return str(frame_path.relative_to(self.root))

    def write_step(
        self,
        *,
        episode_id: str,
        event_id: int,
        step_index: int,
        observation: Observation,
        raw_action: ActionCommand,
        guarded_action: ActionCommand,
        rejection_reason: str | None,
    ) -> None:
        frame_stem = f"{episode_id}_{event_id:06d}"
        record = {
            "episode_id": episode_id,
            "event_id": event_id,
            "step_index": step_index,
            "timestamp_ms": observation.timestamp_ms,
            "instruction": observation.instruction,
            "task_id": observation.task_id,
            "observation_hash": observation.observation_hash(),
            "raw_action": raw_action.to_dict(),
            "guarded_action": guarded_action.to_dict(),
            "rejection_reason": rejection_reason,
            "frame_refs": {
                "rgb_front": self._write_frame(f"{frame_stem}_rgb_front", observation.rgb_front),
                "rgb_wrist": self._write_frame(f"{frame_stem}_rgb_wrist", observation.rgb_wrist),
                "depth_front": self._write_frame(f"{frame_stem}_depth_front", observation.depth_front),
            },
        }
        with self.index_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


class ReplayReader:
    """Reads replay metadata and resolves detached frames."""

    def __init__(self, log_dir: str | Path) -> None:
        self.root = Path(log_dir)
        self.index_path = self.root / "replay.jsonl"

    def records(self) -> Iterator[dict[str, Any]]:
        with self.index_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)

    def load_frames(self, record: dict[str, Any]) -> dict[str, Any]:
        frames: dict[str, Any] = {}
        for frame_name, relative_path in record.get("frame_refs", {}).items():
            if relative_path is None:
                frames[frame_name] = None
                continue
            frames[frame_name] = json.loads((self.root / relative_path).read_text(encoding="utf-8"))
        return frames

    def timeline(self) -> list[dict[str, Any]]:
        return list(self.records())

