#!/usr/bin/env bash
set -euo pipefail
package=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$package/../../third_party/alpasim/experiments/drift_a_traffic/common_env.sh"
need_singularity
cache="$RESULT_ROOT/runtime_cache/bev"
mkdir -p "$cache"
uv_args=()
if [[ -d "$UV_RUNTIME_ROOT" ]]; then
  uv_args=(--bind "$UV_RUNTIME_ROOT:/root/.local/share/uv:ro")
fi
exec "$SINGULARITY_BIN" exec --overlay "$BASE_OVERLAY:ro" \
  "${uv_args[@]}" \
  --bind "$ALPASIM_ROOT:/workspace" --bind "$package:$package:ro" \
  --bind "$RESULT_ROOT:$RESULT_ROOT:ro" --bind "$VIDEO_ROOT:$VIDEO_ROOT" \
  --bind "$cache:/tmp:rw" \
  --bind "$MAP_ROOT:$MAP_ROOT:ro" --bind "$PREPARED_ROOT:$PREPARED_ROOT:ro" \
  --bind "$(dirname "$USDZ_PATH"):$(dirname "$USDZ_PATH"):ro" \
  --env "PYTHONPATH=/repo/src/grpc:/repo/.venv/lib/python3.12/site-packages" \
  --env TMPDIR=/tmp --env XDG_CACHE_HOME=/tmp/.cache --env MPLCONFIGDIR=/tmp/.cache/matplotlib \
  --env PYTHONDONTWRITEBYTECODE=1 --pwd /repo "$BASE_SIF" \
  "${ALPASIM_CONTAINER_PYTHON:-/workspace/cache/alpamayo2-env/bin/python}" "$@"
