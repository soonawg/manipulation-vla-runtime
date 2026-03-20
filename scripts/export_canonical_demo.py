"""Run the canonical demo and export status/log/video assets."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vla_runtime.config import create_session, load_config
from vla_runtime.core.replay import ReplayReader


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export canonical demo artifacts")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "builtin_demo_pick_place.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "assets",
    )
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--fps", type=int, default=6)
    return parser


def _to_uint8(frame: Any) -> list[list[list[int]]]:
    if not isinstance(frame, list):
        raise TypeError("Expected nested list frame payload")
    output: list[list[list[int]]] = []
    for row in frame:
        out_row: list[list[int]] = []
        for pixel in row:
            out_pixel = []
            for channel in pixel:
                value = float(channel)
                if value <= 1.0:
                    value *= 255.0
                out_pixel.append(max(0, min(255, int(round(value)))))
            out_row.append(out_pixel)
        output.append(out_row)
    return output


def _write_ppm(path: Path, frame: list[list[list[int]]]) -> None:
    height = len(frame)
    width = len(frame[0]) if height else 0
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    data = bytearray()
    for row in frame:
        for pixel in row:
            data.extend(pixel[:3])
    path.write_bytes(header + data)


def _run_ffmpeg(command: list[str]) -> None:
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _export_video_assets(frames_dir: Path, output_dir: Path, fps: int) -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to export canonical demo media assets")
    mp4_path = output_dir / "canonical_demo.mp4"
    gif_path = output_dir / "canonical_demo.gif"
    palette_path = output_dir / "canonical_demo_palette.png"
    input_pattern = str(frames_dir / "frame_%04d.ppm")

    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            input_pattern,
            "-vf",
            "scale=256:256:flags=neighbor",
            "-pix_fmt",
            "yuv420p",
            str(mp4_path),
        ]
    )
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            input_pattern,
            "-vf",
            "scale=256:256:flags=neighbor,palettegen",
            str(palette_path),
        ]
    )
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            input_pattern,
            "-i",
            str(palette_path),
            "-lavfi",
            "scale=256:256:flags=neighbor [x]; [x][1:v] paletteuse",
            str(gif_path),
        ]
    )
    if palette_path.exists():
        palette_path.unlink()


async def _run_session(config_path: Path, steps: int, output_dir: Path) -> dict[str, Any]:
    config = load_config(config_path)
    config.setdefault("runtime", {})
    config["runtime"]["max_steps"] = steps
    config["runtime"]["log_dir"] = str((output_dir / "_canonical_run").resolve())
    session = create_session(config)
    status = await session.run_episode(max_steps=steps)
    return status.to_dict()


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(args.output_dir / "_canonical_run", ignore_errors=True)
    shutil.rmtree(args.output_dir / "_canonical_frames", ignore_errors=True)
    status = asyncio.run(_run_session(args.config, args.steps, args.output_dir))

    run_dir = args.output_dir / "_canonical_run"
    replay_dir = run_dir / "replay"
    reader = ReplayReader(replay_dir)
    records = reader.timeline()
    frames_dir = args.output_dir / "_canonical_frames"
    frames_dir.mkdir(exist_ok=True)

    for index, record in enumerate(records):
        frames = reader.load_frames(record)
        rgb = _to_uint8(frames["rgb_front"])
        _write_ppm(frames_dir / f"frame_{index:04d}.ppm", rgb)

    (args.output_dir / "canonical_demo_status.json").write_text(
        json.dumps(status, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    shutil.copyfile(run_dir / "events.jsonl", args.output_dir / "canonical_demo_events.jsonl")
    shutil.copyfile(replay_dir / "replay.jsonl", args.output_dir / "canonical_demo_replay.jsonl")
    _export_video_assets(frames_dir, args.output_dir, args.fps)
    shutil.rmtree(run_dir, ignore_errors=True)
    shutil.rmtree(frames_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
