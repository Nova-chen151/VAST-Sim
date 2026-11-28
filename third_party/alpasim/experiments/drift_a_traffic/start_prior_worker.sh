#!/usr/bin/env bash
set -euo pipefail
output=${1:?worker output directory}
scripts=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="${DRIFT_A_ROOT:?Set DRIFT_A_ROOT}:$scripts"
export MPLCONFIGDIR="$output/matplotlib"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$MPLCONFIGDIR"
exec "${DRIFT_A_PYTHON:?Set DRIFT_A_PYTHON}" -u "$scripts/prior_worker.py" --output "$output"
