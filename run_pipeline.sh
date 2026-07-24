#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="/home/user02/miniconda3/envs/openpi/bin/python"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

"${PYTHON}" "${ROOT}/prepare_labels.py" --config "${ROOT}/config.json"
"${PYTHON}" "${ROOT}/train.py" --config "${ROOT}/config.json" "$@"
