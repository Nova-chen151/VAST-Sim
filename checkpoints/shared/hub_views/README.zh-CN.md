[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# 离线 Hugging Face Hub 软链接视图（`checkpoints/shared/hub_views/`）

本目录**只存放相对软链接与一个 40 字节的 revision 文件**（不复制模型权重），用于在 `HF_HUB_OFFLINE=1` 离线模式下让 `--ego alpamayo-1.5` 与 `--ego alpamayo2` 解析 `nvidia/Cosmos-Reason2-8B` 和 `Qwen/Qwen3-VL-{2B,8B}-Instruct`。

## 目标软链接结构

```text
checkpoints/shared/hub_views/
├── alpamayo2/
│   └── models--nvidia--Cosmos-Reason2-8B/
│       ├── refs/main                                              # 内容：a9fae2cf89dc64db96b12860417f0eb403013bb9
│       └── snapshots/
│           └── a9fae2cf89dc64db96b12860417f0eb403013bb9 -> ../../../../../ego/Alpamayo2/models--nvidia--Cosmos-Reason2-8B
└── alpamayo15/
    ├── models--nvidia--Cosmos-Reason2-8B -> ../alpamayo2/models--nvidia--Cosmos-Reason2-8B
    ├── models--Qwen--Qwen3-VL-8B-Instruct -> ../../alpasim_hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct
    └── models--Qwen--Qwen3-VL-2B-Instruct -> ../../alpasim_hf_cache/hub/models--Qwen--Qwen3-VL-2B-Instruct
```

## 建立软链接命令

下载完成 [`checkpoints/ego/Alpamayo2/`](../../ego/Alpamayo2/README.zh-CN.md) 与 [`checkpoints/shared/alpasim_hf_cache/`](../alpasim_hf_cache/README.zh-CN.md) 后，在仓库根目录执行：

```bash
# Alpamayo 2 视图
mkdir -p checkpoints/shared/hub_views/alpamayo2/models--nvidia--Cosmos-Reason2-8B/{refs,snapshots}
printf 'a9fae2cf89dc64db96b12860417f0eb403013bb9\n' \
  > checkpoints/shared/hub_views/alpamayo2/models--nvidia--Cosmos-Reason2-8B/refs/main
ln -s ../../../../../ego/Alpamayo2/models--nvidia--Cosmos-Reason2-8B \
  checkpoints/shared/hub_views/alpamayo2/models--nvidia--Cosmos-Reason2-8B/snapshots/a9fae2cf89dc64db96b12860417f0eb403013bb9

# Alpamayo 1.5 视图
mkdir -p checkpoints/shared/hub_views/alpamayo15
ln -s ../alpamayo2/models--nvidia--Cosmos-Reason2-8B \
  checkpoints/shared/hub_views/alpamayo15/models--nvidia--Cosmos-Reason2-8B
ln -s ../../alpasim_hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct \
  checkpoints/shared/hub_views/alpamayo15/models--Qwen--Qwen3-VL-8B-Instruct
ln -s ../../alpasim_hf_cache/hub/models--Qwen--Qwen3-VL-2B-Instruct \
  checkpoints/shared/hub_views/alpamayo15/models--Qwen--Qwen3-VL-2B-Instruct
```
