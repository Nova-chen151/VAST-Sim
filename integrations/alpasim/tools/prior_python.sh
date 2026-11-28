#!/usr/bin/env bash
set -euo pipefail
prefix=${DRIFT_A_PYTHON_ROOT:?Set DRIFT_A_PYTHON_ROOT by sourcing the run offline.env}
export PYTHONHOME="$prefix" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
root=${DRIFT_A_ROOT:?Set DRIFT_A_ROOT by sourcing the run offline.env}
overlay=${VAST_PYTHON_OVERLAY:-}
# The supplied base extensions target L40 (sm_89). Keep them immutable and select
# the separately installed Ampere build only for an allocated sm_80 device.
if [ -z "$overlay" ] && [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && [ -d "$root/runtime/vast_cuda80" ]; then
  capability=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=compute_cap --format=csv,noheader | head -1)
  if [ "$capability" = 8.0 ]; then overlay="$root/runtime/vast_cuda80"; fi
fi
if [ -n "$overlay" ] && [ ! -d "$overlay" ]; then
  echo "VAST Python overlay does not exist: $overlay" >&2
  exit 2
fi
export PYTHONPATH="${overlay:+$overlay:}$root"
exec "$prefix/bin/python3.11" "$@"
