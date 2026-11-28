#!/usr/bin/env bash
set -euo pipefail
package=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -n "${ENV_FILE:-}" ]]; then source "$ENV_FILE"; fi
: "${RESULT_ROOT:?Set RESULT_ROOT}"
source "$package/../../third_party/alpasim/experiments/drift_a_traffic/common_env.sh"
need_singularity
require_file "$BASE_SIF" "AlpaSim container"
require_file "$NRE_SIF" "NuRec container"
require_file "$BASE_OVERLAY" "AlpaSim overlay"
command -v sbatch >/dev/null
exec "${PYTHON_BIN:-python3}" "$package/tools/run_drift_a_traffic.py" "$RESULT_ROOT/manifest.json" --check-only
