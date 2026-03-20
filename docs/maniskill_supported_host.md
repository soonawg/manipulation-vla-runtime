# Supported ManiSkill Host

This repository treats real ManiSkill validation differently from the portable built-in demo:

- `configs/builtin_demo_pick_place.yaml` is the zero-driver, portable path used for docs assets.
- `configs/maniskill_pick_place.yaml` is the strict real validation path.

The strict path must not silently fall back to the built-in demo. On an unsupported machine, failure is the expected result.

## Current support policy

The real ManiSkill path is only considered supported on a Linux workstation with:

- Ubuntu
- NVIDIA GPU
- working Vulkan / graphics stack for `sapien`
- working CUDA runtime for `torch`
- a clean `.venv` created with `./scripts/bootstrap_venv.sh --profile maniskill --recreate`

The exact host versions should be pinned here after the first fully green validation run. This repository does not currently claim that every Linux workstation is supported.

Use the copy-paste checklist in [ManiSkill Validation Checklist](/home/cjuais1/miniproject_1/docs/maniskill_validation_checklist.md) when validating a new host.
For a single-command execution path, use `./scripts/run_maniskill_supported_host_validation.sh`.

## Validation sequence

1. Create the ManiSkill profile:

```bash
./scripts/bootstrap_venv.sh --profile maniskill --recreate
```

2. Run the host doctor:

```bash
.venv/bin/python scripts/check_maniskill_env.py
```

Expected success signal:

- exit code `0`
- JSON payload with `make_ok=true`
- JSON payload with `reset_ok=true`

3. Run the strict runtime path:

```bash
PYTHONPATH=src .venv/bin/python -m vla_runtime.cli \
  configs/maniskill_pick_place.yaml \
  --steps 24 \
  --status-path artifacts/maniskill_pick_place/status.json
```

Expected success signal:

- CLI exit code `0`
- `artifacts/maniskill_pick_place/status.json` exists
- `status.extra.mode` is not `builtin_demo`
- `status.extra.probe_ok` is `true`

4. Export real-demo assets:

```bash
.venv/bin/python scripts/export_canonical_demo.py \
  --config configs/maniskill_pick_place.yaml \
  --steps 24
```

Expected success signal:

- status JSON written
- `events.jsonl` written
- `replay.jsonl` written
- media asset export succeeds

## Failure expectations on unsupported hosts

Unsupported hosts should fail loudly with a machine-readable payload instead of dropping to the built-in demo:

- `scripts/check_maniskill_env.py` exits `1`
- strict CLI writes `ok=false`
- failure payload includes `failure_stage`, `failure_repr`, `backend_name`, and `backend_status`
- `backend_status.failure_stage` points at the failing setup step, such as `gymnasium_probe_failed`

## First green host record

Fill this section in after the first fully successful run.

- Ubuntu:
- NVIDIA driver:
- Python:
- torch:
- mani_skill:
- sapien:
- Notes:
