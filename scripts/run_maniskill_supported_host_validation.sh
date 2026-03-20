#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKIP_BOOTSTRAP=0
ARGS=()

while (($#)); do
  case "$1" in
    --skip-bootstrap)
      SKIP_BOOTSTRAP=1
      ;;
    *)
      ARGS+=("$1")
      ;;
  esac
  shift
done

if [[ "${SKIP_BOOTSTRAP}" -ne 1 ]]; then
  "${ROOT_DIR}/scripts/bootstrap_venv.sh" --profile maniskill --recreate
fi

exec "${ROOT_DIR}/.venv/bin/python" \
  "${ROOT_DIR}/scripts/run_maniskill_supported_host_validation.py" \
  "${ARGS[@]}"
