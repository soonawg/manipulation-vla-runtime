# Manipulation VLA Runtime

Embodied AI repos often stop at checkpoints and evaluation code. This project focuses on the missing execution layer for manipulation: one async runtime loop, one guardrail pipeline, one replay format, and one backend contract that can drive a demo today and a ROS2-connected robot later.

![Canonical pick-and-place demo](docs/assets/canonical_demo.gif)

## Quickstart

This repository standardizes on a local `.venv`. `maniskill` and `lerobot` are treated as mutually exclusive install profiles.

```bash
./scripts/bootstrap_venv.sh --profile base --recreate
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=src .venv/bin/python -m vla_runtime.cli configs/mock_dummy.yaml --steps 8 --status-json
.venv/bin/python scripts/export_canonical_demo.py --steps 12
```

## Portable demo

These paths are expected to work on any Linux host with Python 3.10+ and `ffmpeg`.

```bash
PYTHONPATH=src .venv/bin/python -m vla_runtime.cli configs/mock_dummy.yaml --steps 8 --status-json
PYTHONPATH=src .venv/bin/python -m vla_runtime.cli configs/builtin_demo_pick_place.yaml --steps 12 --status-json
.venv/bin/python scripts/export_canonical_demo.py --steps 12
```

## Real ManiSkill on a supported host

Use the strict ManiSkill profile only on a host with a working NVIDIA / Vulkan / SAPIEN stack. The runtime is designed to fail loudly here instead of silently dropping to the built-in demo.

```bash
./scripts/bootstrap_venv.sh --profile maniskill --recreate
.venv/bin/python scripts/check_maniskill_env.py
PYTHONPATH=src .venv/bin/python -m vla_runtime.cli \
  configs/maniskill_pick_place.yaml \
  --steps 24 \
  --status-path artifacts/maniskill_pick_place/status.json
```

The doctor script exits `0` only when `gym.make("PickCube-v1")` and `env.reset()` both succeed. See [Supported ManiSkill Host](docs/maniskill_supported_host.md) for the exact validation sequence and supported-host policy.

## CPU-only headless ManiSkill

If GPU rendering is unavailable, you can still exercise the real `PickCube-v1` environment on CPU in headless mode:

```bash
.venv/bin/python scripts/check_maniskill_env.py --cpu-headless
PYTHONPATH=src .venv/bin/python -m vla_runtime.cli \
  configs/maniskill_pick_place_cpu.yaml \
  --steps 24 \
  --status-path artifacts/maniskill_pick_place_cpu/status.json \
  --status-json
```

This path uses `sim_backend=cpu`, `render_backend=none`, `obs_mode=state_dict`, and a targeted CPU-safe compatibility shim for broken CUDA/Vulkan probing. It validates the real env loop, but it is not a replacement for the supported-host GPU demo/export path.

To validate a candidate host end-to-end and capture the machine spec, use [ManiSkill Validation Checklist](docs/maniskill_validation_checklist.md) plus:

```bash
./scripts/run_maniskill_supported_host_validation.sh
```

If that run is fully green, pin the supported-host record with:

```bash
.venv/bin/python scripts/pin_maniskill_supported_host.py
```

## Real LeRobot on a local model checkout

Profile switching:

```bash
./scripts/bootstrap_venv.sh --profile lerobot --recreate
PYTHONPATH=src .venv/bin/python -m vla_runtime.cli configs/lerobot_bundle_demo.yaml --steps 8 --status-json
export VLA_RUNTIME_LEROBOT_MODEL_PATH=/absolute/path/to/pretrained_model
PYTHONPATH=src .venv/bin/python -m vla_runtime.cli configs/lerobot_local_real.yaml --steps 8 --status-json
```

If `python3 -m venv` fails because `ensurepip` is missing, install the OS `python3-venv` package or install `virtualenv` in user site-packages. The bootstrap script falls back to `python3 -m virtualenv .venv` when available.

## Canonical paths

The repository now has four explicit validation paths:

- `configs/mock_dummy.yaml`: zero-dependency smoke path
- `configs/builtin_demo_pick_place.yaml`: explicit built-in PickCube demo, used for docs assets
- `configs/maniskill_pick_place.yaml`: strict real ManiSkill validation path with `allow_builtin_fallback=false`
- `configs/maniskill_pick_place_cpu.yaml`: strict CPU/headless ManiSkill path for real-env validation without rendering
- `configs/lerobot_local_real.yaml`: real LeRobot local model path using `policy.config.model_path`

`configs/lerobot_bundle_demo.yaml` remains as the local demo-bundle path that exercises non-smoke LeRobot loading without an external model checkout.

## Architecture

![Runtime architecture](docs/assets/runtime_architecture.svg)

## Guardrails and replay

Every action passes through:

- workspace bounds clamp
- max Cartesian delta clamp
- max rotation delta clamp
- gripper range clamp
- stale observation rejection
- policy-timeout fallback hold
- manual e-stop hard stop

Each run writes:

- `events.jsonl`
- `replay/replay.jsonl`
- `replay/frames/*.json`

You can inspect any completed run with the CPU-only replay viewer:

```bash
.venv/bin/python scripts/render_replay_report.py \
  --log-dir configs/artifacts/mock_dummy \
  --output artifacts/mock_dummy_replay.html
```

This produces a standalone HTML file with:

- run summary cards
- per-step timeline with rejection markers
- step search plus policy / rejection filters
- event type filter plus free-text event search
- `rgb_front` preview canvas
- raw event and action payloads

`RuntimeStatus.extra` now carries backend execution details such as `mode`, `probe_ok`, `fallback_reason`, `failure_stage`, and `failure_repr` when a backend exposes them.

Strict backend failures also write a failure payload when you pass `--status-path` or `--status-json`:

```json
{
  "ok": false,
  "failure_stage": "initialize",
  "failure_repr": "RuntimeError(...)",
  "backend_name": "maniskill",
  "backend_status": {
    "mode": "probe_failed",
    "probe_ok": false,
    "failure_stage": "gymnasium_probe_failed"
  }
}
```

## Supported integrations

Policies:

- `MockPolicyAdapter`
- `LeRobotPolicyAdapter`
- `OpenVLAAdapter` in smoke-mode

Backends:

- `DummyBackend`
- `ManiSkillBackend`
- `ROS2RobotBackend`

Public runtime contracts remain:

- `Observation`
- `ActionCommand`
- `RuntimeSession`

ROS2 contract remains fixed:

- Topics: `/vla/action_cmd`, `/vla/status`, `/vla/e_stop`
- Services: `/vla/reset_episode`, `/vla/set_policy`

## LeRobot real-mode

The only documented public real-mode input is `policy.config.model_path`.

- If `model_path` points at the shipped demo bundle, the adapter uses the local bundle wrapper path.
- Otherwise it attempts the upstream LeRobot local-pretrained path through `PreTrainedConfig.from_pretrained(...)`, `get_policy_class(...).from_pretrained(...)`, and `make_pre_post_processors(...)`.

v1 mapping is fixed to:

- `rgb_front` -> front camera image input
- `joint_positions + ee_pose + gripper_state` -> one `agent_pos` vector
- `instruction` -> task string
- `rgb_wrist`, `depth_front` -> ignored optional inputs

## Known limitations

- `maniskill` and `lerobot` are not supported in the same `.venv`; switch profiles with `--recreate`.
- `OpenVLA` remains smoke-mode only.
- Real ManiSkill success depends on local `ManiSkill`/`SAPIEN`/driver setup. The strict config is designed to fail loudly instead of silently dropping to the built-in demo.
- The opt-in real LeRobot test requires `VLA_RUNTIME_LEROBOT_MODEL_PATH` to point at a local pretrained model directory.

## Development

```bash
./scripts/bootstrap_venv.sh --profile base --recreate
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=src .venv/bin/python scripts/benchmark_runtime.py --steps 20
.venv/bin/python scripts/export_canonical_demo.py --steps 12
.venv/bin/pip check
```

Additional project docs:

- [Contributing](CONTRIBUTING.md)
- [Roadmap](ROADMAP.md)
- [Supported ManiSkill Host](docs/maniskill_supported_host.md)
- [ManiSkill Validation Checklist](docs/maniskill_validation_checklist.md)
