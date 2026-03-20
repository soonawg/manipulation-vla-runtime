# Contributing

## Development setup

- Use the repository-local `.venv`.
- Profiles are mutually exclusive: `base`, `maniskill`, `lerobot`.
- Recreate the environment when you switch profiles.

```bash
./scripts/bootstrap_venv.sh --profile base --recreate
```

Examples:

```bash
./scripts/bootstrap_venv.sh --profile maniskill --recreate
./scripts/bootstrap_venv.sh --profile lerobot --recreate
```

If `python3 -m venv` fails because `ensurepip` is missing, install the OS `python3-venv` package or run `python3 -m pip install --user virtualenv`.

## Development workflow

1. `./scripts/bootstrap_venv.sh --profile base --recreate`
2. `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v`
3. `PYTHONPATH=src .venv/bin/python -m vla_runtime.cli configs/mock_dummy.yaml --steps 8 --status-json`
4. `.venv/bin/python scripts/export_canonical_demo.py --steps 12`
5. `.venv/bin/pip check`
6. `.venv/bin/python scripts/render_replay_report.py --log-dir configs/artifacts/mock_dummy --output artifacts/mock_dummy_replay.html`

Integration-specific validation:

- ManiSkill: `./scripts/bootstrap_venv.sh --profile maniskill --recreate`
- ManiSkill doctor: `.venv/bin/python scripts/check_maniskill_env.py`
- Strict ManiSkill run: `PYTHONPATH=src .venv/bin/python -m vla_runtime.cli configs/maniskill_pick_place.yaml --steps 24 --status-path artifacts/maniskill_pick_place/status.json`
- CPU-only headless ManiSkill: `.venv/bin/python scripts/check_maniskill_env.py --cpu-headless` and `PYTHONPATH=src .venv/bin/python -m vla_runtime.cli configs/maniskill_pick_place_cpu.yaml --steps 24 --status-path artifacts/maniskill_pick_place_cpu/status.json`
- LeRobot: `./scripts/bootstrap_venv.sh --profile lerobot --recreate`

## Code expectations

- Keep `Observation`, `ActionCommand`, and `RuntimeSession` stable.
- Backends must fail clearly when real integrations are unavailable.
- Real validation configs must not silently fall back to demos.
- CLI failures must still produce machine-readable status payloads when `--status-path` or `--status-json` is used.
- Replay artifacts must remain readable by `ReplayReader`.

## Pull requests

- Include the exact validation commands you ran.
- Update the README quickstart when config names or install flow changes.
- Add or update at least one contract-level test for any new adapter or backend behavior.
