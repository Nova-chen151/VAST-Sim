#!/usr/bin/env bash
# Standalone renderer endpoint for the recorded single-view pipeline.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${1:?usage: start_renderer.sh RUN_CACHE_DIR [PORT]}"
PORT="${2:-50051}"
BIN="${SINGULARITY_BIN:-singularity}"
mkdir -p "$OUT"/{inductor,extensions,tmp}
OUT="$(cd "$OUT" && pwd)"
mkdir -p "$OUT/tmp/home"/{.triton,cache,cuda}
# An optional cache produced by this same container and GPU architecture
# reduces isolated test startup. Scratch remains private and writable.
if [ -n "${VAST_OMNI_CACHE_ARCHIVE:-}" ]; then
  tar --no-same-owner -xzf "$VAST_OMNI_CACHE_ARCHIVE" -C "$OUT"
elif [ -n "${VAST_OMNI_CACHE_SEED:-}" ]; then
  for cache in inductor extensions tmp/home/.triton; do
    if [ -d "$VAST_OMNI_CACHE_SEED/$cache" ]; then
      cp -a --reflink=auto "$VAST_OMNI_CACHE_SEED/$cache/." "$OUT/$cache/"
    fi
  done
fi
exec "$BIN" exec --nv --writable-tmpfs \
  --bind "$ROOT/checkpoints/renderers/omnidreams:/models:ro" \
  --bind "$ROOT/third_party/omnidreams/pipeline.py:/workspace/flashdreams/integrations/omnidreams/omnidreams/pipeline.py:ro" \
  --bind "$OUT/inductor:/mnt/torchinductor_cache:rw" \
  --bind "$OUT/extensions:/mnt/torch_extensions:rw" \
  --bind "$OUT/tmp:/tmp:rw" \
  --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?gpu}" \
  --env PATH=/workspace/flashdreams/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  --env LD_LIBRARY_PATH=/.singularity.d/libs:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 \
  --env LIBRARY_PATH=/usr/local/cuda/targets/x86_64-linux/lib/stubs:/.singularity.d/libs:/usr/local/cuda/lib64 \
  --env CC=/usr/bin/gcc --env CXX=/usr/bin/g++ --env CUDAHOSTCXX=/usr/bin/g++ \
  --env CUDA_HOME=/usr/local/cuda --env TORCH_EXTENSIONS_DIR=/mnt/torch_extensions \
  --env TORCHINDUCTOR_CACHE_DIR=/mnt/torchinductor_cache --env TMPDIR=/tmp \
  --env HOME=/tmp/home --env TRITON_HOME=/tmp/home --env TRITON_CACHE_DIR=/tmp/home/.triton/cache \
  --env CUDA_CACHE_PATH=/tmp/home/cuda --env XDG_CACHE_HOME=/tmp/home/cache --env MPLCONFIGDIR=/tmp/matplotlib \
  --env HF_HOME=/models --env HF_HUB_CACHE=/models/hub --env HF_HUB_OFFLINE=1 \
  --env HF_DATASETS_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  --env GLOO_SOCKET_IFNAME=lo --env NCCL_SOCKET_IFNAME=lo --env NCCL_IB_DISABLE=1 \
  --env OMNIDREAMS_SINGLE_SESSION_RELEASE_ONESHOT=1 \
  --pwd /workspace/flashdreams "${VAST_OMNI_IMAGE:-$ROOT/runtime/omnidreams/flashdreams.sif}" \
  torchrun --nnodes=1 --nproc_per_node=1 --master_addr=127.0.0.1 --master_port="$((PORT+13))" -m omnidreams.grpc.server \
  --pipeline_config_name omnidreams-sv-2steps-chunk2-loc6-lightvae-lighttae-perf \
  --host "${OMNIDREAMS_HOST:-127.0.0.1}" --port "$PORT" --output_format jpeg --jpeg_quality 90
