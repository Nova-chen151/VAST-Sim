#!/usr/bin/env bash
#SBATCH --partition=intel
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=drift-a-bev
#SBATCH --output=drift-a-bev-%j.out
set -euo pipefail
package=${DRIFT_A_TRAFFIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
if [[ -n "${ENV_FILE:-}" ]]; then source "$ENV_FILE"; fi
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "${VIDEO_ROOT:?Set VIDEO_ROOT}"
"${BEV_PYTHON:-$package/tools/bev_container.sh}" "$package/tools/export_bev.py" \
  --manifest "${RESULT_ROOT:?Set RESULT_ROOT}/manifest.json" --index 0 \
  --map-root "${MAP_ROOT:?Set MAP_ROOT}" --output-root "${VIDEO_ROOT:?Set VIDEO_ROOT}"

exec "${BEV_PYTHON:-$package/tools/bev_container.sh}" "$package/tools/export_cameras.py" \
  --manifest "$RESULT_ROOT/manifest.json" --output-root "$VIDEO_ROOT"
