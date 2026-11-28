#!/usr/bin/env bash
: "${ALPASIM_ROOT:?Set ALPASIM_ROOT}"
export DRIVERS_DIR="${DRIVERS_DIR:-$ALPASIM_ROOT/alpasim-source/data/drivers}"
export CACHE_DIR="${CACHE_DIR:-$ALPASIM_ROOT/cache}"
export BASE_SIF="${BASE_SIF:-$ALPASIM_ROOT/containers/alpasim-base-0.134.0.sif}"
export NRE_SIF="${NRE_SIF:-$ALPASIM_ROOT/containers/nre-ga-26.04.sif}"
export BASE_OVERLAY="${BASE_OVERLAY:-$CACHE_DIR/alpasim-base-root-overlay.img}"
export CONTROLLER_PYTHON_OVERRIDE="${CONTROLLER_PYTHON_OVERRIDE:-$CACHE_DIR/python-overrides/casadi-3.7.2}"
export PYTHON_OVERRIDE="$CONTROLLER_PYTHON_OVERRIDE"
export UV_RUNTIME_ROOT="${UV_RUNTIME_ROOT:-$HOME/.local/share/uv}"
export BASEPORT="${BASEPORT:-6000}"
export SINGULARITY_BIN="${SINGULARITY_BIN:-singularity}"

need_singularity() {
  command -v "$SINGULARITY_BIN" >/dev/null || { echo "Container command unavailable: $SINGULARITY_BIN" >&2; return 1; }
}
require_file() {
  [ -s "$1" ] || { echo "Missing $2: $1" >&2; return 1; }
}
