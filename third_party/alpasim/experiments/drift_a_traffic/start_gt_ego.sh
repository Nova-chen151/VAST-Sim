#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common_env.sh"
RUN_DIR="${1:?run}"
PORT="${2:?port}"
mkdir -p "$RUN_DIR/tmp" "$RUN_DIR/ego-evidence"
: "${BENCH_MODEL:?model}" "${GT_EGO_DRIVER_SOURCE:?driver}" "${GT_EGO_SUPPORT_ROOT:?support}"
: "${VAST_ROOT:?bundle}"
export CUDA_VISIBLE_DEVICES="${DRIVER_CUDA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:?gpu}}"
MODEL_ASSETS="$VAST_ROOT/checkpoints/ego"
DEPS="$VAST_ROOT/runtime/ego_deps"
BINDS=(--bind "$VAST_ROOT:$VAST_ROOT:ro" --bind "$GT_EGO_DRIVER_SOURCE:/repo/src/driver/src/alpasim_driver:ro"
       --bind "$GT_EGO_SUPPORT_ROOT:/mnt/gt-ego-support:ro" --bind "$ALPASIM_ROOT:/workspace:ro")
ENV_EXTRA=()
PLUGIN_PATH=
case "$BENCH_MODEL" in
  alpamayo1_5)
    BINDS+=(--bind "$MODEL_ASSETS/Alpamayo-1.5/models--nvidia--Alpamayo-1.5-10B:/mnt/uploads/models--nvidia--Alpamayo-1.5-10B:ro"
            --bind "$MODEL_ASSETS/Alpamayo-1.5/models--nvidia--Alpamayo-1.5-10B:/workspace/uploads/models--nvidia--Alpamayo-1.5-10B:ro")
    # The checkpoint uses Cosmos-Reason2; default-config serialization also
    # resolves Qwen3-VL. Both processor caches are available in this view.
    ENV_EXTRA+=(--env "HF_HUB_CACHE=$VAST_ROOT/checkpoints/shared/hub_views/alpamayo15") ;;
  alpamayo2)
    BINDS+=(--bind "$MODEL_ASSETS/Alpamayo2/models--nvidia--Alpamayo2-Super:/mnt/uploads/alpamayo2-offline/models/models--nvidia--Alpamayo2-Super:ro"
            --bind "$MODEL_ASSETS/Alpamayo2/models--nvidia--Cosmos-Reason2-8B:/mnt/uploads/models--nvidia--Cosmos-Reason2-8B:ro"
            --bind "$MODEL_ASSETS/Alpamayo2/models--nvidia--Alpamayo2-Super:/workspace/uploads/alpamayo2-offline/models/models--nvidia--Alpamayo2-Super:ro"
            --bind "$MODEL_ASSETS/Alpamayo2/models--nvidia--Cosmos-Reason2-8B:/workspace/uploads/models--nvidia--Cosmos-Reason2-8B:ro")
    PLUGIN_PATH="$VAST_ROOT/third_party/ego_drivers/models/alpamayo2:"
    ENV_EXTRA+=(--env "HF_HUB_CACHE=$VAST_ROOT/checkpoints/shared/hub_views/alpamayo2") ;;
  transfuser)
    BINDS+=(--bind "$MODEL_ASSETS/TransFuser:/mnt/drivers/transfuser:ro"
            --bind "$VAST_ROOT/third_party/ego_drivers/transfuser:/mnt/python-overrides/alpasim_transfuser:ro"
            --bind "$DEPS/transfuser:/mnt/transfuser-deps:ro")
    PLUGIN_PATH="$VAST_ROOT/integrations/alpasim/vendor/plugin_metadata:/mnt/transfuser-deps:"
    ENV_EXTRA+=(--env ALPASIM_TRANSFUSER_GPU_COMPAT=1 --env ALPASIM_TRANSFUSER_INFERENCE_FP32=1) ;;
  vavam)
    BINDS+=(--bind "$MODEL_ASSETS/VAVAM:/mnt/drivers/vavam:ro") ;;
  qwen_drive_sft|qwen_drive_rl|simwam|drivewam)
    family="$BENCH_MODEL"
    if [[ "$family" == qwen* ]]; then family=qwen; fi
    wrapper="$VAST_ROOT/third_party/ego_drivers/plugins/$VAST_RENDERER"
    model_config="$VAST_PROFILE_DIR/external-service.yaml"
    [[ -s "$model_config" && -d "$wrapper/alpasim_extra_ego" ]]
    PLUGIN_PATH="$DEPS/python:$wrapper:$wrapper/python:"
    if [[ "$family" != qwen ]]; then PLUGIN_PATH="$DEPS/envs/$family:$PLUGIN_PATH"; fi
    ENV_EXTRA+=(--env "EXTRA_EGO_ASSETS=$VAST_ROOT/checkpoints" --env "EXTRA_EGO_SOURCES=$VAST_ROOT/third_party/ego_drivers/models"
                --env "EXTRA_EGO_ROOT=$wrapper" --env DIFFSYNTH_SKIP_DOWNLOAD=true
                --env "HF_HOME=$DEPS/hf_cache" --env "TOKENIZERS_PARALLELISM=false")
    ;;
  alpamayo_r1) ;;
  *) echo "Unknown ego $BENCH_MODEL";exit 2 ;;
esac
PYTHONPATH_IN="${PLUGIN_PATH}/mnt/python-overrides:/repo/src/driver/src:/mnt/gt-ego-support/src/grpc:/mnt/gt-ego-support/src/utils:/mnt/gt-ego-support/src/plugins:/mnt/gt-ego-support/src/controller:/mnt/gt-ego-support/src/runtime:/repo/.venv/lib/python3.12/site-packages"
case "$BENCH_MODEL" in
  qwen_drive_sft|qwen_drive_rl|simwam|drivewam)
    DRIVER=(-m alpasim_extra_ego.service --config "$model_config" --port "$PORT" --output "/mnt/output/ego-evidence") ;;
  *)
    DRIVER=("$SCRIPT_DIR/driver_entry.py" --config-path=/mnt/output --config-name=driver-config.yaml host=0.0.0.0 "port=$PORT" hydra.run.dir=/mnt/output/hydra/driver) ;;
esac
exec "$SINGULARITY_BIN" exec --nv --writable-tmpfs --overlay "$BASE_OVERLAY:ro" \
  --bind "$UV_RUNTIME_ROOT:/root/.local/share/uv:ro" \
  --bind "$CONTROLLER_PYTHON_OVERRIDE:/mnt/python-overrides:ro" \
  --bind "$DRIVERS_DIR:/mnt/drivers:ro" \
  --bind "$RUN_DIR:/mnt/output" --bind "$RUN_DIR/tmp:/tmp:rw" \
  --bind "$ALPASIM_ROOT/hf_cache:/root/.cache/huggingface:ro" \
  "${BINDS[@]}" --bind "$SCRIPT_DIR:$SCRIPT_DIR:ro" --pwd /repo \
  --env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" --env PYTHONDONTWRITEBYTECODE=1 \
  --env "PYTHONPATH=$PYTHONPATH_IN" \
  --env LD_LIBRARY_PATH=/mnt/python-overrides/casadi:/workspace/cache/alpamayo2-env/lib/python3.12/site-packages/casadi:/repo/.venv/lib/python3.12/site-packages/casadi \
  --env HF_HOME=/root/.cache/huggingface --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  --env TMPDIR=/tmp --env XDG_CACHE_HOME=/mnt/output/tmp --env MPLCONFIGDIR=/mnt/output/tmp/matplotlib \
  --env "BENCH_MODEL=$BENCH_MODEL" --env "NUREC_SEED=$NUREC_SEED" \
  --env "NUREC_SIX_CAMERAS=${NUREC_SIX_CAMERAS:-0}" \
  "${ENV_EXTRA[@]}" "$BASE_SIF" /workspace/cache/alpamayo2-env/bin/python "${DRIVER[@]}"
