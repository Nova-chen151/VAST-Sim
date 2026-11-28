#!/usr/bin/env bash
# Generate one AlpaSim 0.134.0 benchmark configuration without starting services.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_env.sh"
UV_RUNTIME_ARGS=()
if [ -d "${UV_RUNTIME_ROOT}" ]; then
  UV_RUNTIME_ARGS=(--bind "${UV_RUNTIME_ROOT}:/root/.local/share/uv:ro")
else
  echo "managed uv runtime not present: ${UV_RUNTIME_ROOT}" >&2
fi
INTEGRATION_ROOT="${DRIFT_A_TRAFFIC_ROOT:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
TRAFFIC_CONFIG_OVERRIDE="${INTEGRATION_ROOT}/../../third_party/alpasim/src/wizard/configs/trafficsim/traffic.yaml"
[ -s "${TRAFFIC_CONFIG_OVERRIDE}" ] || { echo "missing neutral traffic config: ${TRAFFIC_CONFIG_OVERRIDE}" >&2; exit 2; }

MODEL="${1:?usage: $0 <alpamayo_r1|transfuser|vavam> <open|full> <run-dir>}"
MODE="${2:?usage: $0 <alpamayo_r1|transfuser|vavam> <open|full> <run-dir>}"
RUN_DIR="${3:?usage: $0 <alpamayo_r1|transfuser|vavam> <open|full> <run-dir>}"
SCENE_DURATION_US="${ALPASIM_SCENE_DURATION_US:-20000000}"
case "${MODEL}" in
  alpamayo1_5|alpamayo2|qwen_drive_sft|qwen_drive_rl|simwam|drivewam|transfuser)
    # Topology only. The task's hashed GT resolved files replace these defaults
    # before launch; no placeholder model is loaded.
    [ "${NUREC_GT_RESOLVED_CONFIG:-0}" = 1 ] || { echo "GT resolved config required for ${MODEL}" >&2; exit 2; }
    DRIVER_NAME=alpamayo1
    DRIVER_OVERRIDES=()
    ;;
  alpamayo_r1)
    DRIVER_NAME=alpamayo1
    DRIVER_OVERRIDES=(driver.model.checkpoint_path=/mnt/drivers/alpamayo1/Alpamayo-R1-10B)
    ;;
  vavam)
    DRIVER_NAME=vavam
    DRIVER_OVERRIDES=()
    ;;
  *) echo "ERROR: unsupported model: ${MODEL}" >&2; exit 2 ;;
esac
FULL_SKIP_DRIVER_DURING_FORCE_GT=false
if [ "${MODEL}" = alpamayo_r1 ]; then
  # Preserve the repository's native Alpamayo warm-up requirement.  Its
  # interface requires 1.5 s of ego-pose history before the first drive call.
  FULL_SKIP_DRIVER_DURING_FORCE_GT=true
fi
[ -n "${BENCH_CAMPAIGN_ROOT:-}" ] || { echo "ERROR: BENCH_CAMPAIGN_ROOT is required" >&2; exit 2; }
case "${RUN_DIR}" in
  "${BENCH_CAMPAIGN_ROOT}"/*) ;;
  *) echo "ERROR: run directory must be inside ${BENCH_CAMPAIGN_ROOT}" >&2; exit 2 ;;
esac

case "${MODE}" in
  open)
    MODE_OVERRIDES=(
      +physics=disabled
      +runtime.endpoints.driver.skip=false
      runtime.endpoints.controller.skip=false
      runtime.endpoints.trafficsim.skip=true
      "runtime.simulation_config.force_gt_duration_us=${SCENE_DURATION_US}"
      runtime.simulation_config.skip_driver_during_force_gt=false
      runtime.simulation_config.route_generator_type=RECORDED
    )
    if [ "${MODEL}" = alpamayo_r1 ] && [ "${ALPASIM_ALPAMAYO_OPEN_HISTORY_FIX:-0}" = 1 ]; then
      MODE_OVERRIDES+=(
        runtime.simulation_config.driver_warmup_duration_us=1500000
        +eval.aggregation_modifiers.remove_preengagement_timesteps=false
        eval.aggregation_modifiers.remove_timesteps_before_first_driver_response=true
      )
    fi
    ;;
  full)
    MODE_OVERRIDES=(
      +physics=implemented_in_renderer
      trafficsim=traffic
      runtime.endpoints.controller.skip=false
      runtime.simulation_config.force_gt_duration_us=3000000
      "runtime.simulation_config.skip_driver_during_force_gt=${FULL_SKIP_DRIVER_DURING_FORCE_GT}"
    )
    ;;
  *) echo "ERROR: mode must be open or full" >&2; exit 2 ;;
esac

# The task selects one scene. Its asset directory may contain links to other
# USDZ scenes, so recursive discovery must not become the runtime task list.
SCENE_IDS_JSON="$("${PYTHON_BIN:-python3}" - "${NUREC_TASK:?NUREC_TASK is required}" "${SCENE_UUID}" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    task = json.load(stream)
scene_id = task.get("scene_id")
if not isinstance(scene_id, str) or not scene_id.strip():
    raise SystemExit("The task must define one nonempty scene_id")
if task.get("scene_uuid") != sys.argv[2]:
    raise SystemExit("Task scene_uuid differs from SCENE_UUID")
print(json.dumps([scene_id], ensure_ascii=True))
PY
)"

need_singularity
require_file "${BASE_SIF}" "alpasim-base 0.134.0 SIF"
require_file "${BASE_OVERLAY}" "alpasim-base root overlay"
require_file "${SCENE_USDZ}" "target NuRec USDZ"

RUNTIME_CACHE_ROOT="${RUNTIME_CACHE_ROOT:-${RUN_DIR}/runtime_cache}"
mkdir -p "${RUN_DIR}" "${RUN_DIR}/hydra" "${RUNTIME_CACHE_ROOT}/cache/uv" \
  "${RUNTIME_CACHE_ROOT}/nre-artifacts/ego-hoods" \
  "${ALPASIM_ROOT}/hf_cache"

"${SINGULARITY_BIN}" exec --nv --writable-tmpfs --pwd /repo \
  --overlay "${BASE_OVERLAY}:ro" \
  "${UV_RUNTIME_ARGS[@]}" \
  --bind "${PYTHON_OVERRIDE}:/mnt/python-overrides:ro" \
  --bind "${ALPASIM_ROOT}:/workspace:ro" \
  --bind "${VAST_ROOT}/checkpoints:/checkpoints:ro" \
  --bind "${RUNTIME_CACHE_ROOT}/nre-artifacts:/workspace/cache/nre-artifacts:rw" \
  --bind "${SCENE_DIR}:/mnt/selected-scene:ro" \
  --bind "${RUN_DIR}:/mnt/benchmark-run" \
  --bind "${RUN_DIR}/hydra:/repo/outputs" \
  --bind "${RUNTIME_CACHE_ROOT}:/codex_uv_cache:rw" \
  --bind "${SCRIPT_DIR}:${SCRIPT_DIR}:ro" \
  --bind "${TRAFFIC_CONFIG_OVERRIDE}:/repo/src/wizard/configs/trafficsim/traffic.yaml:ro" \
  --env PYTHONPATH=/mnt/python-overrides \
  --env XDG_CACHE_HOME=/codex_uv_cache/cache --env UV_CACHE_DIR=/codex_uv_cache/cache/uv \
  "${BASE_SIF}" \
    uv run --no-sync alpasim_wizard \
    deploy=local topology=1gpu "driver=${DRIVER_NAME}" \
    "${DRIVER_OVERRIDES[@]}" \
    "${MODE_OVERRIDES[@]}" \
    wizard.run_method=NONE \
    hydra.run.dir=/mnt/benchmark-run/hydra \
    wizard.debug_flags.use_localhost=true \
    wizard.prometheus.start_prometheus=false \
    wizard.prometheus.file_sd_dir=null \
    "wizard.baseport=${BASEPORT}" \
    "wizard.run_name=benchmark-${MODEL}-${MODE}" \
    wizard.log_dir=/mnt/benchmark-run \
    defines.drivers=/workspace/alpasim-source/data/drivers \
    defines.sensordata=/workspace/cache/nre-artifacts \
    defines.trafficsim_models=/workspace/alpasim-source/data/trafficsim-models \
    defines.hf_cache=/workspace/hf_cache \
    scenes.scene_cache=/workspace/cache/nre-artifacts \
    scenes.local_usdz_dir=/mnt/selected-scene \
    "scenes.scene_ids=${SCENE_IDS_JSON}" scenes.test_suite_id=null \
    runtime.max_rollout_retries=0 \
    runtime.simulation_config.n_rollouts=1 \
    "runtime.simulation_config.n_sim_steps=${N_SIM_STEPS:-20}" \
    eval.enabled=true \
    eval.num_processes=4 \
    "eval.video.render_video=$([ "${NUREC_NATIVE_VIDEO:-1}" = 1 ] && echo true || echo false)" \
    eval.video.video_layouts='[DEFAULT]'

# Apply only campaign protocol fields; preserve the resolved ego/service configs.
"${SINGULARITY_BIN}" exec --nv --writable-tmpfs --pwd /repo \
  --overlay "${BASE_OVERLAY}:ro" \
  "${UV_RUNTIME_ARGS[@]}" \
  --bind "${RUN_DIR}:/mnt/benchmark-run" \
  --bind "${RUNTIME_CACHE_ROOT}:/codex_uv_cache:rw" \
  --bind "${BENCH_CAMPAIGN_ROOT}:${BENCH_CAMPAIGN_ROOT}" \
  --bind "${DRIFT_A_TRAFFIC_ROOT}:${DRIFT_A_TRAFFIC_ROOT}:ro" \
  --bind "${VAST_ROOT}:${VAST_ROOT}:ro" \
  --bind "${SCRIPT_DIR}:${SCRIPT_DIR}:ro" \
  --bind "${TRAFFIC_CONFIG_OVERRIDE}:/repo/src/wizard/configs/trafficsim/traffic.yaml:ro" \
  --env PYTHONPATH=/mnt/python-overrides \
  --env XDG_CACHE_HOME=/codex_uv_cache/cache --env UV_CACHE_DIR=/codex_uv_cache/cache/uv \
  "${BASE_SIF}" uv run --no-sync python \
  "$SCRIPT_DIR/patch_run_config.py" --run /mnt/benchmark-run \
  --task "$NUREC_TASK"

printf 'Generated %s-loop configuration in %s\n' "${MODE}" "${RUN_DIR}"
