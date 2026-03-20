# ManiSkill Validation Checklist

Use this checklist on a candidate supported host after switching the repository to the `maniskill` profile.

## Recommended path

Use the all-in-one runner unless you are debugging a specific step:

```bash
./scripts/run_maniskill_supported_host_validation.sh
```

That wrapper performs:

- `.venv` recreation with the `maniskill` profile
- `pip check`
- host facts capture
- doctor run
- strict runtime run
- real demo export

If the run succeeds and you want to update the doc in the same pass:

```bash
./scripts/run_maniskill_supported_host_validation.sh --pin-docs
```

If you already recreated `.venv` manually, skip bootstrap:

```bash
./scripts/run_maniskill_supported_host_validation.sh --skip-bootstrap
```

## 1. Recreate the environment

```bash
./scripts/bootstrap_venv.sh --profile maniskill --recreate
.venv/bin/pip check
```

Success criteria:

- `.venv/.profile` is `maniskill`
- `pip check` prints `No broken requirements found.`

## 2. Collect host facts

```bash
.venv/bin/python scripts/collect_maniskill_host_facts.py \
  --output artifacts/maniskill_host_facts.json
```

Expected artifact:

- `artifacts/maniskill_host_facts.json`

This file captures:

- OS / kernel / Python version
- `nvidia-smi` presence and driver summary
- `vulkaninfo --summary` presence and output
- current `.venv` profile
- current doctor report

If this machine becomes the first fully green host, copy the successful OS / driver / package versions from this file into [Supported ManiSkill Host](/home/cjuais1/miniproject_1/docs/maniskill_supported_host.md).

## 3. Run the doctor

```bash
.venv/bin/python scripts/check_maniskill_env.py \
  > artifacts/maniskill_doctor.json
```

Success criteria:

- exit code `0`
- `artifacts/maniskill_doctor.json` contains `make_ok=true`
- `artifacts/maniskill_doctor.json` contains `reset_ok=true`

If this step fails, stop here. Do not claim the host is supported.

## 4. Run the strict runtime path

```bash
PYTHONPATH=src .venv/bin/python -m vla_runtime.cli \
  configs/maniskill_pick_place.yaml \
  --steps 24 \
  --status-path artifacts/maniskill_pick_place/status.json \
  --status-json
```

Success criteria:

- command exit code `0`
- [status.json](/home/cjuais1/miniproject_1/artifacts/maniskill_pick_place/status.json) exists
- `probe_ok=true`
- `mode` is not `builtin_demo`

Failure criteria:

- `ok=false`
- `failure_stage=initialize`
- `backend_status.failure_stage` points at the failing setup step

## 5. Export real-demo assets

```bash
.venv/bin/python scripts/export_canonical_demo.py \
  --config configs/maniskill_pick_place.yaml \
  --steps 24
```

Success criteria:

- demo media export succeeds
- status / events / replay artifacts are regenerated from the real ManiSkill path

## 6. Pin the supported-host record

After the first green run:

```bash
.venv/bin/python scripts/pin_maniskill_supported_host.py
```

This command validates the green-run artifacts and updates [Supported ManiSkill Host](/home/cjuais1/miniproject_1/docs/maniskill_supported_host.md).

Keep the generated `status.json`, doctor JSON, host facts JSON, and demo assets as evidence for the release note or README update.
