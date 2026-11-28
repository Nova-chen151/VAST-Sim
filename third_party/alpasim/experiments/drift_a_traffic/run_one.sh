#!/usr/bin/env bash
# Run one model/mode/scene inside an existing Slurm GPU job.
# The commands mirror the wizard-generated Docker Compose service commands.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export BENCH_MODEL="${1:?usage: $0 <alpamayo_r1|transfuser|vavam> <open|full> <run-dir>}"
MODE="${2:?usage: $0 <alpamayo_r1|transfuser|vavam> <open|full> <run-dir>}"
RUN_DIR="${3:?usage: $0 <alpamayo_r1|transfuser|vavam> <open|full> <run-dir>}"
source "${SCRIPT_DIR}/common_env.sh"
case "${BENCH_MODEL}" in alpamayo_r1|alpamayo1_5|alpamayo2|qwen_drive_sft|qwen_drive_rl|simwam|drivewam|transfuser|vavam) ;; *) echo "invalid model: ${BENCH_MODEL}" >&2; exit 2 ;; esac
case "${MODE}" in open|full) ;; *) echo "invalid mode: ${MODE}" >&2; exit 2 ;; esac
[ -n "${BENCH_CAMPAIGN_ROOT:-}" ] || { echo "BENCH_CAMPAIGN_ROOT is required" >&2; exit 2; }
case "${RUN_DIR}" in "${BENCH_CAMPAIGN_ROOT}"/*) ;; *) echo "run dir outside benchmark root" >&2; exit 2 ;; esac

[ "${ALPASIM_ENABLE_VALIDATION:-0}" = "1" ] || {
  echo "Refusing to run without ALPASIM_ENABLE_VALIDATION=1" >&2
  exit 2
}
[ -n "${SLURM_JOB_ID:-}" ] || { echo "must run inside a Slurm job" >&2; exit 2; }
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "no Slurm GPU visible" >&2; exit 2; }
driver_version="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n '1p')"
driver_major="${driver_version%%.*}"
NRE_COMPAT_ARGS=()
renderer_kind="${VAST_RENDERER:-nurec}"
renderer_image="$NRE_SIF"
if [ "$renderer_kind" = omnidreams ]; then
  renderer_image="${VAST_OMNI_IMAGE:?Set the packaged OmniDreams container}"
  [ "$driver_major" -ge 580 ] || { echo "OmniDreams requires the validated 580-series driver"; exit 78; }
fi
# Opt-in for the existing 26.04 image, validated with a real render on L40.
# Only the renderer uses its bundled CUDA forward-compatibility libraries.
if [ "${ALPASIM_NRE_BUNDLED_COMPAT:-0}" = 1 ]; then
  [ "${driver_version}" = 550.54.14 ] || { echo "Unvalidated NRE compatibility driver: ${driver_version}" >&2; exit 3; }
  NRE_COMPAT_ARGS=(
    --env PYTHONPYCACHEPREFIX=/tmp/traffic_support_pycache
    --env LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/cuda/lib64:/.singularity.d/libs
  )
elif [ "${driver_major}" -lt 570 ]; then
  echo "GPU Driver ${driver_major} is below required major 570" >&2
  exit 3
fi

for required in "${BASE_SIF}" "${renderer_image}" "${SCENE_USDZ}"; do
  [ -s "${required}" ] || { echo "missing required file: ${required}" >&2; exit 2; }
done
# Older nodes used a read-only overlay to expose the image's uv Python tree.
# Current 0.134.0 images already contain a usable uv/Python installation; keep
# the overlay when present but do not make a missing optional cache artifact a
# false startup failure.
BASE_OVERLAY_ARGS=()
if [ -s "${BASE_OVERLAY}" ]; then
  BASE_OVERLAY_ARGS=(--overlay "${BASE_OVERLAY}:ro")
else
  echo "optional BASE_OVERLAY not present; using image uv/Python: ${BASE_OVERLAY}" >&2
fi
UV_RUNTIME_ARGS=()
if [ -d "${UV_RUNTIME_ROOT}" ]; then
  UV_RUNTIME_ARGS=(--bind "${UV_RUNTIME_ROOT}:/root/.local/share/uv:ro")
else
  echo "managed uv runtime not present: ${UV_RUNTIME_ROOT}" >&2
fi
if [ -e "${RUN_DIR}" ]; then
  echo "Refusing to reuse existing run directory: ${RUN_DIR}" >&2
  exit 73
fi

case "${MODE}" in
  open) mode_port_offset=0 ;;
  full) mode_port_offset=40 ;;
esac
# Stay below the kernel ephemeral client-port range in the isolated namespace.
job_port_seed=$((17000 + (SLURM_JOB_ID % 300) * 20))
export BASEPORT=$((job_port_seed + mode_port_offset))
export N_SIM_STEPS="${N_SIM_STEPS:-20}"
export RUNTIME_CACHE_ROOT="${RUN_DIR}/runtime_cache"
bash "${SCRIPT_DIR}/generate_config.sh" "${BENCH_MODEL}" "${MODE}" "${RUN_DIR}"
mkdir -p "${RUN_DIR}/provenance"
cp "${SCRIPT_DIR}/run_one.sh" "${SCRIPT_DIR}/generate_config.sh" \
  "${SCRIPT_DIR}/common_env.sh" "${RUN_DIR}/provenance/"
sha256sum "${RUN_DIR}/provenance/"* >"${RUN_DIR}/provenance/script-sha256.txt"
printf 'ALPASIM_ROOT=%q BENCH_CAMPAIGN_ROOT=%q BENCH_MODEL=%q SCENE_UUID=%q SCENE_DIR=%q SCENE_USDZ=%q ALPASIM_SCENE_DURATION_US=%q N_SIM_STEPS=%q bash %q %q %q %q\n' \
  "${ALPASIM_ROOT}" "${BENCH_CAMPAIGN_ROOT}" "${BENCH_MODEL}" "${SCENE_UUID}" \
  "${SCENE_DIR}" "${SCENE_USDZ}" "${ALPASIM_SCENE_DURATION_US}" "${N_SIM_STEPS}" \
  "${SCRIPT_DIR}/run_one.sh" "${BENCH_MODEL}" "${MODE}" "${RUN_DIR}" \
  >"${RUN_DIR}/provenance/execution-command.sh"

NETWORK_CONFIG="${RUN_DIR}/generated-network-config.yaml"
endpoint_port() {
  local service="$1"
  awk -v section="${service}:" '
    $1 == section { active=1; next }
    active && $0 !~ /^[[:space:]]/ { exit }
    active && /address:/ {
      value=$0
      sub(/^.*address:[[:space:]]*/, "", value)
      gsub(/["\047]/, "", value)
      count=split(value, parts, ":")
      print parts[count]
      exit
    }
  ' "${NETWORK_CONFIG}"
}

if [ "${MODE}" = full ]; then
  renderer_config_port="$(endpoint_port renderer)"
  standalone_physics_port="$((renderer_config_port + 1))"
  awk -v port="${standalone_physics_port}" '
    /^physics:/ { in_physics=1 }
    in_physics && /address:/ { sub(/[0-9]+$/, port); in_physics=0 }
    { print }
  ' "${NETWORK_CONFIG}" >"${NETWORK_CONFIG}.standalone-physics"
  cp "${NETWORK_CONFIG}.standalone-physics" "${NETWORK_CONFIG}"
fi

RENDERER_PORT="$(endpoint_port renderer)"
DRIVER_PORT="$(endpoint_port driver)"
PHYSICS_PORT="$(endpoint_port physics)"
TRAFFIC_PORT="$(endpoint_port trafficsim)"
CONTROLLER_PORT="$(endpoint_port controller)"
[ -n "${RENDERER_PORT}" ] || { echo "renderer endpoint missing" >&2; exit 1; }

# Keep renderer and Python compiler caches in a job-visible, writable tree.
# The old /tmp bind sources were created by some launchers only after the
# renderer container was started; Singularity then failed before the process
# could create them (and shared /tmp may be non-writable on compute nodes).
WARP_CACHE_DIR="${WARP_CACHE_DIR:-${CACHE_DIR}/warp}"
mkdir -p "${RUN_DIR}/controller" "${RUN_DIR}/nre-cache" "${RUN_DIR}/xdg-cache" \
  "${RUN_DIR}/tmp" \
  "${WARP_CACHE_DIR}" "${ALPASIM_ROOT}/hf_cache" \
  "${RUNTIME_CACHE_ROOT}/cache" "${RUNTIME_CACHE_ROOT}/uv" \
  "${RUNTIME_CACHE_ROOT}/renderer_home_cache" "${RUNTIME_CACHE_ROOT}/renderer_ptx_cache" \
  "${RUN_DIR}/tmp/renderer_home" \
  "${RUNTIME_CACHE_ROOT}/torchinductor" "${RUNTIME_CACHE_ROOT}/torch_extensions" \
  "${RUNTIME_CACHE_ROOT}/triton"
declare -a SERVICE_PIDS=()
GPU_MONITOR_PID=""
GPU_MONITOR_LOG="${RUN_DIR}/gpu-memory.csv"

stop_gpu_monitor() {
  if [ -n "${GPU_MONITOR_PID}" ]; then
    kill "${GPU_MONITOR_PID}" 2>/dev/null || true
    wait "${GPU_MONITOR_PID}" 2>/dev/null || true
    GPU_MONITOR_PID=""
  fi
}

cleanup() {
  local pid any_alive deadline
  stop_gpu_monitor
  # Every service is launched with setsid, so terminate its whole process
  # group. Killing only the Singularity parent can leave CUDA children alive
  # and make GPU memory accumulate across sequential modes in one Slurm job.
  for pid in "${SERVICE_PIDS[@]:-}"; do
    kill -TERM -- "-${pid}" 2>/dev/null || true
  done
  deadline=$((SECONDS + 20))
  while [ "${SECONDS}" -lt "${deadline}" ]; do
    any_alive=0
    for pid in "${SERVICE_PIDS[@]:-}"; do
      if kill -0 -- "-${pid}" 2>/dev/null; then
        any_alive=1
        break
      fi
    done
    [ "${any_alive}" -eq 1 ] || break
    sleep 1
  done
  for pid in "${SERVICE_PIDS[@]:-}"; do
    kill -KILL -- "-${pid}" 2>/dev/null || true
  done
  for pid in "${SERVICE_PIDS[@]:-}"; do wait "${pid}" 2>/dev/null || true; done
  SERVICE_PIDS=()
}
trap cleanup EXIT INT TERM

if [ "${ALPASIM_MONITOR_GPU:-0}" = "1" ]; then
  monitor_gpu_id="${RASTA_ALLOCATED_GPU_IDS:-${CUDA_VISIBLE_DEVICES%%,*}}"
  printf '%s\n' 'timestamp,gpu_index,memory_used_mib,memory_total_mib,utilization_gpu_percent' \
    >"${GPU_MONITOR_LOG}"
  nvidia-smi --id="${monitor_gpu_id}" \
    --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu \
    --format=csv,noheader,nounits --loop=1 >>"${GPU_MONITOR_LOG}" 2>&1 &
  GPU_MONITOR_PID="$!"
fi
if true; then
  setsid python3 "$SCRIPT_DIR/monitor_gpu_roles.py" --out "$RUN_DIR/gpu_process_memory.jsonl" \
    --gpu-ids "${RASTA_ALLOCATED_GPU_IDS:-$CUDA_VISIBLE_DEVICES}" >"$RUN_DIR/gpu_monitor.log" 2>&1 &
  SERVICE_PIDS+=("$!")
fi

wait_port() {
  local name="$1" port="$2" pid="$3" log="$4" deadline=$((SECONDS + 600))
  until (exec 3<>"/dev/tcp/127.0.0.1/${port}") 2>/dev/null; do
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "${name} exited before opening localhost:${port}; log tail:" >&2
      tail -n 100 "${log}" >&2 || true
      return 1
    fi
    [ "${SECONDS}" -lt "${deadline}" ] || {
      echo "timeout waiting for ${name} on localhost:${port}" >&2
      tail -n 100 "${log}" >&2 || true
      return 1
    }
    sleep 2
  done
  if ! kill -0 "$pid" 2>/dev/null; then
    tail -60 "$log" >&2 || true
    echo "$name exited before its own listener became ready" >&2
    return 1
  fi
  echo "${name} ready on localhost:${port}"
}

BASE_COMMON=(
  "${BASE_OVERLAY_ARGS[@]}"
  "${UV_RUNTIME_ARGS[@]}"
  --writable-tmpfs
  --bind "${PYTHON_OVERRIDE}:/mnt/python-overrides:ro"
  --env PYTHONPATH=/mnt/python-overrides
  --env XDG_CACHE_HOME=/tmp/.cache
  --env UV_CACHE_DIR=/codex_uv_cache/cache/uv
  --env TORCHINDUCTOR_CACHE_DIR=/codex_uv_cache/cache/torchinductor
  --env TORCH_EXTENSIONS_DIR=/codex_uv_cache/cache/torch_extensions
  --env TRITON_CACHE_DIR=/codex_uv_cache/cache/triton
  --bind "${RUN_DIR}/tmp:/tmp:rw"
  --bind "${RUNTIME_CACHE_ROOT}:/codex_uv_cache:rw"
  --env TMPDIR=/tmp --env TEMP=/tmp --env TMP=/tmp
  --pwd /repo
  --bind "${NUREC_RUNTIME_SOURCE}:/repo/src/runtime/alpasim_runtime:ro"
  --bind "${NUREC_EVAL_SOURCE}:/repo/src/eval/src/eval:ro"
  --bind "${NUREC_TRAFFICSIM_SOURCE}:/repo/src/trafficsim/alpasim_trafficsim:ro"
  --bind "${DRIFT_A_TRAFFIC_ROOT}:${DRIFT_A_TRAFFIC_ROOT}:ro"
  --bind "${BENCH_CAMPAIGN_ROOT}:${BENCH_CAMPAIGN_ROOT}:rw"
  --bind "${SCENE_DIR}:${SCENE_DIR}:ro"
  --bind "${PREPARED_ROOT}:${PREPARED_ROOT}:ro"
  --bind "${SCRIPT_DIR}:${SCRIPT_DIR}:ro"
)

renderer_log="${RUN_DIR}/renderer.log"
if [ "$renderer_kind" = omnidreams ]; then
  env CUDA_VISIBLE_DEVICES="${VAST_RENDERER_GPU:-$CUDA_VISIBLE_DEVICES}"     setsid bash "$VAST_ROOT/integrations/alpasim/renderer_omnidreams.sh" "${VAST_RENDERER_WORK:-$RUN_DIR/tmp/omni}" "$RENDERER_PORT"       >"$renderer_log" 2>&1 &
else
renderer_kernels="/app/internal/scripts/pycena/runtime/pycena_nrm_full.runfiles/_main/libs/nrend/ptx_cache"
  env CUDA_VISIBLE_DEVICES="${VAST_RENDERER_GPU:-$CUDA_VISIBLE_DEVICES}" \
  setsid "${SINGULARITY_BIN}" exec --nv --writable-tmpfs \
  --bind "${SCENE_DIR}:/mnt/nre-data:ro" \
  --bind "${CACHE_DIR}/nre-artifacts/ego-hoods:/mnt/ego-hoods:ro" \
  --bind "${RUN_DIR}/nre-cache:/mnt/nre-cache:rw" \
  --bind "${RUN_DIR}/tmp:/tmp:rw" \
  --bind "${RUNTIME_CACHE_ROOT}:/codex_uv_cache:rw" \
  --bind "${RUNTIME_CACHE_ROOT}/renderer_home_cache:/root/.cache:rw" \
  --bind "${RUNTIME_CACHE_ROOT}/renderer_ptx_cache:${renderer_kernels}:rw" \
  --env XDG_CACHE_HOME=/codex_uv_cache/cache --env UV_CACHE_DIR=/codex_uv_cache/uv --env OMP_NUM_THREADS=1 \
  --env HOME=/tmp/renderer_home --env MPLCONFIGDIR=/codex_uv_cache/cache/matplotlib \
  --env TORCHINDUCTOR_CACHE_DIR=/codex_uv_cache/torchinductor --env TORCH_EXTENSIONS_DIR=/codex_uv_cache/torch_extensions --env TRITON_CACHE_DIR=/codex_uv_cache/triton \
  "${NRE_COMPAT_ARGS[@]}" \
  "${NRE_SIF}" \
  /app/internal/scripts/pycena/runtime/pycena_nrm_full serve-grpc \
    "--port=${RENDERER_PORT}" --host=0.0.0.0 \
    '--artifact-glob=/mnt/nre-data/./**/*.usdz' \
    --egocar-hood-dir=/mnt/ego-hoods --no-enable-nrend \
    --download-cache-dir /mnt/nre-cache --cache-size=5 --max-workers=4 \
    --enable-editing-actors \
  >"${renderer_log}" 2>&1 &
fi
SERVICE_PIDS+=("$!")
wait_port renderer "${RENDERER_PORT}" "$!" "${renderer_log}"

if [ "${MODE}" = full ]; then
  [ -n "${PHYSICS_PORT}" ] || { echo "physics endpoint missing" >&2; exit 1; }
  physics_log="${RUN_DIR}/physics.log"
  env CUDA_VISIBLE_DEVICES="${VAST_PRIOR_GPU:-$CUDA_VISIBLE_DEVICES}" \
  setsid "${SINGULARITY_BIN}" exec --nv "${BASE_COMMON[@]}" \
    --bind "${SCENE_DIR}:/mnt/nre-data:ro" \
    --bind "${WARP_CACHE_DIR}:/mnt/warp" \
    --env WARP_CACHE_DIR=/mnt/warp \
    "${BASE_SIF}" \
    uv run --no-sync python -m alpasim_physics.server '--artifact-glob=/mnt/nre-data/**/*.usdz' \
      --host=0.0.0.0 "--port=${PHYSICS_PORT}" --cache-size=1 \
      --use-ground-mesh=true \
    >"${physics_log}" 2>&1 &
  SERVICE_PIDS+=("$!")
  wait_port physics "${PHYSICS_PORT}" "$!" "${physics_log}"
fi

if true; then
  [ -n "${DRIVER_PORT}" ] || { echo "driver endpoint missing" >&2; exit 1; }
  driver_log="${RUN_DIR}/driver.log"
  DRIVER_ENV=(--env HF_HOME=/root/.cache/huggingface --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env MPLCONFIGDIR=/var/tmp/matplotlib)
  if [ "${BENCH_MODEL}" = transfuser ]; then
    DRIVER_ENV+=(--env ALPASIM_TRANSFUSER_GPU_COMPAT=1)
    if true; then DRIVER_ENV+=(--env ALPASIM_TRANSFUSER_INFERENCE_FP32=1); fi
  fi
  if true; then
    env CUDA_VISIBLE_DEVICES="${DRIVER_CUDA_VISIBLE_DEVICES:-$CUDA_VISIBLE_DEVICES}" \
      setsid bash "$SCRIPT_DIR/start_gt_ego.sh" "$RUN_DIR" "$DRIVER_PORT" \
      >"${driver_log}" 2>&1 &
  else
  setsid "${SINGULARITY_BIN}" exec --nv "${BASE_COMMON[@]}" \
    --bind "${DRIVERS_DIR}:/mnt/drivers:ro" \
    --bind "${RUN_DIR}:/mnt/output" \
    --bind "${ALPASIM_ROOT}/hf_cache:/root/.cache/huggingface:ro" \
    "${DRIVER_ENV[@]}" \
    --env "BENCH_MODEL=${BENCH_MODEL}" \
    --env "NUREC_SEED=${NUREC_SEED}" \
    --env "NUREC_SIX_CAMERAS=${NUREC_SIX_CAMERAS:-0}" \
    --env "NUREC_AUDIT_R1_INPUT=${NUREC_AUDIT_R1_INPUT:-0}" \
    "${BASE_SIF}" \
    uv run --no-sync python "$SCRIPT_DIR/driver_entry.py" --config-path=/mnt/output \
      --config-name=driver-config.yaml host=0.0.0.0 "port=${DRIVER_PORT}" \
      hydra.run.dir=/mnt/output/hydra/driver \
    >"${driver_log}" 2>&1 &
  fi
  SERVICE_PIDS+=("$!")
  wait_port driver "${DRIVER_PORT}" "$!" "${driver_log}"

  [ -n "${CONTROLLER_PORT}" ] || { echo "controller endpoint missing" >&2; exit 1; }
  controller_log="${RUN_DIR}/controller.log"
  GT_CONTROLLER_ARGS=()
  if true; then
    : "${GT_EGO_SUPPORT_ROOT:?frozen selected GT controller source required}"
    GT_CONTROLLER_ARGS=(--bind "$GT_EGO_SUPPORT_ROOT/src/controller/alpasim_controller:/repo/src/controller/alpasim_controller:ro")
  fi
  setsid "${SINGULARITY_BIN}" exec "${BASE_COMMON[@]}" \
    "${GT_CONTROLLER_ARGS[@]}" \
    --bind "${RUN_DIR}/controller:/mnt/output" \
    --bind "${RUN_DIR}:/mnt/config:ro" \
    "${BASE_SIF}" \
    uv run --no-sync python -m alpasim_controller.server "--port=${CONTROLLER_PORT}" \
      --log_dir=/mnt/output --log-level=INFO \
      --config=/mnt/config/controller-config.yaml \
    >"${controller_log}" 2>&1 &
  SERVICE_PIDS+=("$!")
  wait_port controller "${CONTROLLER_PORT}" "$!" "${controller_log}"
fi

if [ "${MODE}" = full ]; then
  [ -n "${TRAFFIC_PORT}" ] || { echo "trafficsim endpoint missing" >&2; exit 1; }
  worker_url=""
  mkdir -p "$RUN_DIR/prior_worker"
  env CUDA_VISIBLE_DEVICES="${VAST_PRIOR_GPU:-$CUDA_VISIBLE_DEVICES}" \
    setsid bash "$SCRIPT_DIR/start_prior_worker.sh" "$RUN_DIR/prior_worker" \
    >"$RUN_DIR/prior_worker.log" 2>&1 &
  worker_pid=$!
  SERVICE_PIDS+=("$worker_pid")
  worker_deadline=$((SECONDS + 900))
  until [ -s "$RUN_DIR/prior_worker/ready.json" ]; do
    kill -0 "$worker_pid" || { tail -60 "$RUN_DIR/prior_worker.log"; exit 1; }
    [ "$SECONDS" -lt "$worker_deadline" ] || { echo "Drift-A worker startup timeout"; exit 1; }
    sleep 2
  done
  worker_port=$("${PYTHON_BIN:-python3}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["port"])' "$RUN_DIR/prior_worker/ready.json")
  worker_url="http://127.0.0.1:$worker_port"
  traffic_log="${RUN_DIR}/trafficsim.log"
  env CUDA_VISIBLE_DEVICES="${VAST_PRIOR_GPU:-$CUDA_VISIBLE_DEVICES}" \
  setsid "${SINGULARITY_BIN}" exec --nv "${BASE_COMMON[@]}" \
    --bind "${SCENE_DIR}:/mnt/nre-data:ro" \
    --bind "${RUN_DIR}:/mnt/log_dir" \
    --env "NUREC_EXTRA_RUNTIME_CHECKS=$NUREC_EXTRA_RUNTIME_CHECKS" \
    --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
    "${BASE_SIF}" \
    uv run --no-sync python "$SCRIPT_DIR/traffic_server.py" \
      --config /mnt/log_dir/trafficsim-config.yaml \
      --task "$NUREC_TASK" \
      --output /mnt/log_dir/traffic_audit --worker-url "$worker_url" \
    >"${traffic_log}" 2>&1 &
  SERVICE_PIDS+=("$!")
  wait_port trafficsim "${TRAFFIC_PORT}" "$!" "${traffic_log}"
fi

runtime_log="${RUN_DIR}/runtime.log"
start_epoch="$(date +%s)"
set +e
"${SINGULARITY_BIN}" exec "${BASE_COMMON[@]}" \
  --bind "${SCENE_DIR}:/mnt/nre-data:ro" \
  --bind "${RUN_DIR}:/mnt/log_dir" \
  "${BASE_SIF}" \
  uv run --no-sync python -m alpasim_runtime.simulate \
    --user-config=/mnt/log_dir/generated-user-config-0.yaml \
    --network-config=/mnt/log_dir/generated-network-config.yaml \
    --log-dir=/mnt/log_dir --log-level=INFO \
    --array-job-dir=/mnt/log_dir \
    --eval-config=/mnt/log_dir/eval-config.yaml \
  >"${runtime_log}" 2>&1
runtime_status=$?
set -e
elapsed=$(( $(date +%s) - start_epoch ))
stop_gpu_monitor
gpu_peak_mib=""
gpu_peak_gib=""
if [ -s "${GPU_MONITOR_LOG}" ]; then
  gpu_peak_mib="$(awk -F',' '
    NR > 1 {
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", $3)
      if ($3 ~ /^[0-9]+([.][0-9]+)?$/) {
        value=$3 + 0
        if (!seen || value > peak) peak=value
        seen=1
      }
    }
    END { if (seen) printf "%.0f", peak }
  ' "${GPU_MONITOR_LOG}")"
  if [ -n "${gpu_peak_mib}" ]; then
    gpu_peak_gib="$(awk -v mib="${gpu_peak_mib}" 'BEGIN { printf "%.3f", mib / 1024 }')"
  fi
fi
printf 'mode=%s\nruntime_status=%s\nelapsed_seconds=%s\n' \
  "${MODE}" "${runtime_status}" "${elapsed}" >"${RUN_DIR}/run-result.txt"
printf 'model=%s\ngpu_name=%s\n' "${BENCH_MODEL}" \
  "$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n '1p')" >>"${RUN_DIR}/run-result.txt"
if [ -n "${gpu_peak_mib}" ]; then
  printf 'gpu_peak_mib=%s\ngpu_peak_gib=%s\ngpu_monitor=%s\n' \
    "${gpu_peak_mib}" "${gpu_peak_gib}" "${GPU_MONITOR_LOG}" \
    >>"${RUN_DIR}/run-result.txt"
fi
[ "${runtime_status}" -eq 0 ] || {
  echo "${MODE} runtime failed with status ${runtime_status}; log tail:" >&2
  tail -n 160 "${runtime_log}" >&2 || true
  exit "${runtime_status}"
}

if [ "${NUREC_NATIVE_VIDEO:-1}" = 0 ]; then
  actual_log="$(find "${RUN_DIR}/rollouts" -mindepth 3 -maxdepth 3 -type f -name rollout.asl -print -quit 2>/dev/null || true)"
  [ -n "$actual_log" ] || { echo "runtime returned success without actual rollout log" >&2; exit 4; }
  printf 'native_video_export=disabled\nactual_log=%s\n' "$actual_log" >>"${RUN_DIR}/run-result.txt"
  echo "Actual rollout retained; video export is a separate CPU task."
  exit 0
fi
video="$(find "${RUN_DIR}/rollouts" -mindepth 3 -maxdepth 3 -type f -name '*.mp4' -print -quit 2>/dev/null || true)"
[ -n "${video}" ] || { echo "runtime succeeded but no evaluation MP4 was found" >&2; exit 4; }
case "${MODE}" in
  open) output_name=open_loop.mp4 ;;
  full) output_name=full_closed_loop.mp4 ;;
esac
output_dir="${VALIDATION_OUTPUT_DIR:-${OUTPUTS_DIR}}"
case "${output_dir}" in
  "${BENCH_CAMPAIGN_ROOT}"/*) ;;
  *) echo "output directory outside benchmark root: ${output_dir}" >&2; exit 2 ;;
esac
mkdir -p "${output_dir}"
output_link="${output_dir}/${output_name}"
[ ! -e "${output_link}" ] && [ ! -L "${output_link}" ] || {
  echo "refusing to replace existing output: ${output_link}" >&2
  exit 73
}
ln -s "$(realpath --relative-to="${output_dir}" "${video}")" "${output_link}"
printf 'video=%s\nlink=%s\n' "${video}" "${output_link}" >>"${RUN_DIR}/run-result.txt"
echo "${MODE} validation complete: ${output_link}"
