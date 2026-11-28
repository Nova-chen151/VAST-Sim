[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# Offline Hugging Face Hub Views (`checkpoints/shared/hub_views/`)

This directory contains **only relative symlinks and a 40-byte revision file** (no duplicate weights) so that `--ego alpamayo-1.5` and `--ego alpamayo2` can resolve `nvidia/Cosmos-Reason2-8B` and `Qwen/Qwen3-VL-{2B,8B}-Instruct` offline when `HF_HUB_OFFLINE=1`.

## Expected Symlink Layout

```text
checkpoints/shared/hub_views/
├── alpamayo2/
│   └── models--nvidia--Cosmos-Reason2-8B/
│       ├── refs/main                                              # contains: a9fae2cf89dc64db96b12860417f0eb403013bb9
│       └── snapshots/
│           └── a9fae2cf89dc64db96b12860417f0eb403013bb9 -> ../../../../../ego/Alpamayo2/models--nvidia--Cosmos-Reason2-8B
└── alpamayo15/
    ├── models--nvidia--Cosmos-Reason2-8B -> ../alpamayo2/models--nvidia--Cosmos-Reason2-8B
    ├── models--Qwen--Qwen3-VL-8B-Instruct -> ../../alpasim_hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct
    └── models--Qwen--Qwen3-VL-2B-Instruct -> ../../alpasim_hf_cache/hub/models--Qwen--Qwen3-VL-2B-Instruct
```

## Setup Commands

Run from the repository root after downloading [`checkpoints/ego/Alpamayo2/`](../../ego/Alpamayo2/README.md) and [`checkpoints/shared/alpasim_hf_cache/`](../alpasim_hf_cache/README.md):

```bash
# Alpamayo 2 hub view
mkdir -p checkpoints/shared/hub_views/alpamayo2/models--nvidia--Cosmos-Reason2-8B/{refs,snapshots}
printf 'a9fae2cf89dc64db96b12860417f0eb403013bb9\n' \
  > checkpoints/shared/hub_views/alpamayo2/models--nvidia--Cosmos-Reason2-8B/refs/main
ln -s ../../../../../ego/Alpamayo2/models--nvidia--Cosmos-Reason2-8B \
  checkpoints/shared/hub_views/alpamayo2/models--nvidia--Cosmos-Reason2-8B/snapshots/a9fae2cf89dc64db96b12860417f0eb403013bb9

# Alpamayo 1.5 hub view
mkdir -p checkpoints/shared/hub_views/alpamayo15
ln -s ../alpamayo2/models--nvidia--Cosmos-Reason2-8B \
  checkpoints/shared/hub_views/alpamayo15/models--nvidia--Cosmos-Reason2-8B
ln -s ../../alpasim_hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct \
  checkpoints/shared/hub_views/alpamayo15/models--Qwen--Qwen3-VL-8B-Instruct
ln -s ../../alpasim_hf_cache/hub/models--Qwen--Qwen3-VL-2B-Instruct \
  checkpoints/shared/hub_views/alpamayo15/models--Qwen--Qwen3-VL-2B-Instruct
```
