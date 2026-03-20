#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
PROFILE_FILE="${VENV_DIR}/.profile"
VIRTUALENV_APP_DATA="${ROOT_DIR}/.venv-cache"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PROFILE="base"
RECREATE=0

usage() {
  cat <<EOF
Usage: ./scripts/bootstrap_venv.sh [--profile base|maniskill|lerobot] [--recreate]

Profiles are mutually exclusive:
  base       -> .[yaml,dev]
  maniskill  -> .[yaml,dev,maniskill]
  lerobot    -> .[yaml,dev,lerobot]
EOF
}

while (($#)); do
  case "$1" in
    --profile)
      shift
      PROFILE="${1:-}"
      ;;
    --profile=*)
      PROFILE="${1#*=}"
      ;;
    --recreate)
      RECREATE=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
  shift
done

case "${PROFILE}" in
  base)
    EXTRAS="yaml,dev"
    ;;
  maniskill)
    EXTRAS="yaml,dev,maniskill"
    ;;
  lerobot)
    EXTRAS="yaml,dev,lerobot"
    ;;
  *)
    echo "error: unsupported profile: ${PROFILE}" >&2
    usage >&2
    exit 1
    ;;
esac

if [[ -d "${VENV_DIR}" && -f "${PROFILE_FILE}" ]]; then
  CURRENT_PROFILE="$(<"${PROFILE_FILE}")"
  if [[ "${CURRENT_PROFILE}" != "${PROFILE}" && "${RECREATE}" -ne 1 ]]; then
    echo "error: ${VENV_DIR} is configured for profile '${CURRENT_PROFILE}', not '${PROFILE}'." >&2
    echo "rerun with --recreate to replace the environment." >&2
    exit 1
  fi
fi

if [[ "${RECREATE}" -eq 1 ]]; then
  rm -rf "${VENV_DIR}"
fi

mkdir -p "${VIRTUALENV_APP_DATA}"
export VIRTUALENV_OVERRIDE_APP_DATA="${VIRTUALENV_APP_DATA}"

if ! "${PYTHON_BIN}" -m venv "${VENV_DIR}"; then
  echo "warning: stdlib venv creation failed; trying virtualenv fallback" >&2
  "${PYTHON_BIN}" -m virtualenv "${VENV_DIR}"
fi
if ! "${VENV_DIR}/bin/pip" install --upgrade pip; then
  echo "warning: pip upgrade failed; continuing with bundled pip" >&2
fi
"${VENV_DIR}/bin/pip" install --no-build-isolation -e "${ROOT_DIR}[${EXTRAS}]"
printf '%s\n' "${PROFILE}" > "${PROFILE_FILE}"

cat <<EOF
Virtual environment ready at ${VENV_DIR}
Profile: ${PROFILE}

Selected install:
  ${VENV_DIR}/bin/pip install -e .[${EXTRAS}]

Switch profiles:
  ./scripts/bootstrap_venv.sh --profile base --recreate
  ./scripts/bootstrap_venv.sh --profile maniskill --recreate
  ./scripts/bootstrap_venv.sh --profile lerobot --recreate

Validation:
  PYTHONPATH=src ${VENV_DIR}/bin/python -m unittest discover -s tests -v
  PYTHONPATH=src ${VENV_DIR}/bin/python -m vla_runtime.cli configs/mock_dummy.yaml --steps 8 --status-json
  ${VENV_DIR}/bin/python scripts/export_canonical_demo.py --steps 12
  ${VENV_DIR}/bin/pip check
EOF
