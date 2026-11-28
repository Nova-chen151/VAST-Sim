#!/usr/bin/env bash
#SBATCH --export=ALL
set -euo pipefail
envfile=${1:?offline.env}
source "$envfile"
package="$DRIFT_A_TRAFFIC_ROOT"
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/vast.${SLURM_JOB_ID:?}.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
mkdir "$scratch/home" "$scratch/tmp"
export HOME="$scratch/home" SINGULARITY_TMPDIR="$scratch/tmp" SINGULARITY_CACHEDIR="$scratch/home/sif"
export PYTHON_BIN="${VAST_PYTHON_BIN:-$(command -v python3)}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 UV_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export SINGULARITYENV_UV_OFFLINE=1 APPTAINERENV_UV_OFFLINE=1
export WANDB_MODE=disabled WANDB_DISABLED=true
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
unset CC CXX CPP CFLAGS CXXFLAGS CPPFLAGS LDFLAGS CMAKE_PREFIX_PATH CUDAHOSTCXX
# Role names use the IDs Slurm actually exposes on this node.
IFS=, read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:?Allocate GPUs using Slurm}"
if [ "${#GPUS[@]}" -lt "$VAST_GPU_COUNT" ]; then
  echo "Model/renderer profile requires $VAST_GPU_COUNT allocated GPU(s)." >&2
  exit 2
fi
export DRIVER_CUDA_VISIBLE_DEVICES="${GPUS[0]}"
export VAST_PRIOR_GPU="${GPUS[${#GPUS[@]}-1]}"
export VAST_RENDERER_GPU="$VAST_PRIOR_GPU"
version=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n '1p')
if [ "$VAST_RENDERER" = omnidreams ] && [ "${version%%.*}" -lt 580 ]; then
  echo "OmniDreams renderer requires NVIDIA driver >=580; this node reports $version." >&2
  exit 78
fi
source "$package/../../third_party/alpasim/experiments/drift_a_traffic/common_env.sh"
# Prepare each filesystem once per offline job, as in the previously validated package.
extract() {
  local image=$1 out=$2 id
  id=$("$SINGULARITY_BIN" sif list "$image" | awk '/FS \(Squashfs\// {print $1; exit}')
  test -n "$id"
  "$SINGULARITY_BIN" sif dump "$id" "$image" > "$scratch/image.squashfs"
  local extraction_cpus=${SLURM_CPUS_ON_NODE:-${SLURM_CPUS_PER_TASK:-7}}
  if (( extraction_cpus > 7 )); then extraction_cpus=7; fi
  unsquashfs -no-progress -no-xattrs -processors "$extraction_cpus" \
    -dest "$out" "$scratch/image.squashfs"
  rm -- "$scratch/image.squashfs"
}
extract "$BASE_SIF" "$scratch/alpasim"
export BASE_SIF="$scratch/alpasim"
if [ "$VAST_RENDERER" = nurec ]; then
  extract "$NRE_SIF" "$scratch/nurec"
  export NRE_SIF="$scratch/nurec"
else
  extract "$VAST_OMNI_IMAGE" "$scratch/omni"
  export VAST_OMNI_IMAGE="$scratch/omni"
  export VAST_RENDERER_WORK="$scratch/renderer_work"
fi
if [ "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n '1p')" = 550.54.14 ] && [ "$VAST_RENDERER" = nurec ]; then
  export ALPASIM_NRE_BUNDLED_COMPAT=1
fi
unshare -Urn bash -euc '
 ip link set lo up
 "$PYTHON_BIN" - <<'"'"'PY'"'"'
import errno,socket
with socket.socket() as s:
    s.settimeout(2)
    assert s.connect_ex(("192.0.2.1",443)) in (errno.ENETUNREACH,errno.EHOSTUNREACH)
PY
 "$PYTHON_BIN" "$DRIFT_A_TRAFFIC_ROOT/tools/run_drift_a_traffic.py" "$RESULT_ROOT/manifest.json"
 if [ "${VAST_SMOKE:-0}" = 1 ]; then
   mkdir -p "$VIDEO_ROOT"
   "$DRIFT_A_TRAFFIC_ROOT/tools/bev_container.sh" "$DRIFT_A_TRAFFIC_ROOT/checks/check_smoke.py" "$RESULT_ROOT" > "$RESULT_ROOT/smoke_receipt.json"
   cat "$RESULT_ROOT/smoke_receipt.json"
 elif [ "${VAST_NO_EXPORT:-0}" != 1 ]; then
   bash "$DRIFT_A_TRAFFIC_ROOT/export_bev.sbatch"
   "$DRIFT_A_TRAFFIC_ROOT/tools/bev_container.sh" "$DRIFT_A_TRAFFIC_ROOT/checks/check_rollout.py" "$RESULT_ROOT" > "$RESULT_ROOT/acceptance_receipt.json"
   cat "$RESULT_ROOT/acceptance_receipt.json"
 fi
'
