"""Command line interface for the runtime."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
from typing import Any

from vla_runtime.config import create_session, load_config
from vla_runtime.core.runtime import RuntimeSession


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manipulation VLA runtime")
    parser.add_argument("config", type=Path, help="Path to a JSON or YAML configuration file")
    parser.add_argument("--steps", type=int, default=None, help="Optional max steps override")
    parser.add_argument("--status-path", type=Path, default=None, help="Optional path to save final status JSON")
    parser.add_argument(
        "--status-json",
        action="store_true",
        help="Print a final JSON status payload instead of a human summary.",
    )
    return parser


async def _run(args: argparse.Namespace) -> dict[str, object]:
    config = load_config(args.config)
    session = create_session(config)
    status = await session.run_episode(max_steps=args.steps)
    return status.to_dict()


def _write_status(status_path: Path | None, payload: dict[str, Any]) -> None:
    if status_path is None:
        return
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _build_failure_payload(
    *,
    exc: Exception,
    config: dict[str, Any] | None,
    session: RuntimeSession | None,
) -> dict[str, Any]:
    if session is not None:
        stage = "initialize" if not session._connected else "run_episode"
        return session.build_failure_payload(stage=stage, exc=exc)

    backend_name = "unknown"
    if config is not None:
        backend_name = str(config.get("backend", {}).get("type", "unknown"))
    return {
        "ok": False,
        "failure_stage": "session_create" if config is not None else "config_load",
        "failure_repr": repr(exc),
        "backend_name": backend_name,
        "backend_status": {},
    }


async def run_command(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    config: dict[str, Any] | None = None
    session: RuntimeSession | None = None
    try:
        config = load_config(args.config)
        session = create_session(config)
        status = await session.run_episode(max_steps=args.steps)
        return 0, status.to_dict()
    except Exception as exc:
        return 1, _build_failure_payload(exc=exc, config=config, session=session)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    exit_code, status = asyncio.run(run_command(args))
    _write_status(args.status_path, status)
    if args.status_json:
        print(json.dumps(status, indent=2, sort_keys=True))
        raise SystemExit(exit_code)
    if exit_code == 0:
        print(
            "episode={episode_id} steps={step_index} policy={active_policy} e_stop={e_stop_active}".format(
                **status
            )
        )
        raise SystemExit(0)
    print(
        "ok={ok} stage={failure_stage} backend={backend_name} reason={failure_repr}".format(
            **status
        ),
        file=sys.stderr,
    )
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
