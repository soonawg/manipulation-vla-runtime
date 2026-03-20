"""Simple end-to-end benchmark for the runtime."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vla_runtime.adapters.mock import MockPolicyAdapter
from vla_runtime.core.runtime import RuntimeConfig, RuntimeSession
from vla_runtime.integrations.dummy import DummyBackend


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark the manipulation VLA runtime")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--control-hz", type=float, default=20.0)
    parser.add_argument("--policy-hz", type=float, default=5.0)
    return parser


async def run_benchmark(steps: int, control_hz: float, policy_hz: float) -> dict[str, float]:
    with tempfile.TemporaryDirectory(prefix="vla-runtime-bench-") as tmpdir:
        policy = MockPolicyAdapter()
        policy.load({"seed": 11, "action_scale": 0.01})
        backend = DummyBackend()
        session = RuntimeSession(
            backend=backend,
            policy=policy,
            runtime_config=RuntimeConfig(
                control_hz=control_hz,
                policy_hz=policy_hz,
                max_steps=steps,
                log_dir=tmpdir,
            ),
        )
        started = time.perf_counter()
        status = await session.run_episode(max_steps=steps)
        elapsed = time.perf_counter() - started
        return {
            "steps": float(steps),
            "elapsed_s": elapsed,
            "effective_hz": steps / elapsed,
            "last_latency_ms": status.last_inference_latency_ms,
        }


def main() -> None:
    args = build_parser().parse_args()
    result = asyncio.run(run_benchmark(args.steps, args.control_hz, args.policy_hz))
    print(
        "steps={steps:.0f} elapsed={elapsed_s:.3f}s effective_hz={effective_hz:.2f} "
        "last_latency_ms={last_latency_ms:.2f}".format(**result)
    )


if __name__ == "__main__":
    main()

