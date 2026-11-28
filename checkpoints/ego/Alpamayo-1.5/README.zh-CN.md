[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# Alpamayo 1.5 权重（`checkpoints/ego/Alpamayo-1.5/`）

供 `--ego alpamayo-1.5` 在 `nurec` 和 `omnidreams` 渲染器下使用。

## 需要下载的模型

- **Hugging Face**：[`nvidia/Alpamayo-1.5-10B`](https://huggingface.co/nvidia/Alpamayo-1.5-10B) *（受限仓库，请先同意 OpenMDW-1.1 许可）*
- **约占空间**：约 22.2 GB（5 个 safetensors 分片 + `model.safetensors.index.json` + `config.json`）

## 目标目录结构

```text
checkpoints/ego/Alpamayo-1.5/
└── models--nvidia--Alpamayo-1.5-10B/
    ├── config.json
    ├── model.safetensors.index.json
    ├── model-00001-of-00005.safetensors
    ├── ...
    └── model-00005-of-00005.safetensors
```

## 下载命令

```bash
huggingface-cli download nvidia/Alpamayo-1.5-10B \
  --local-dir checkpoints/ego/Alpamayo-1.5/models--nvidia--Alpamayo-1.5-10B
```

## 附加依赖

Alpamayo 1.5 通过离线 Hugging Face Hub 视图解析其 VLM 与处理器配置：
1. 按 [`checkpoints/ego/Alpamayo2/README.zh-CN.md`](../Alpamayo2/README.zh-CN.md) 下载 `nvidia/Cosmos-Reason2-8B` 至 `checkpoints/ego/Alpamayo2/models--nvidia--Cosmos-Reason2-8B/`。
2. 按 [`checkpoints/shared/alpasim_hf_cache/README.zh-CN.md`](../../shared/alpasim_hf_cache/README.zh-CN.md) 准备 Qwen3-VL 2B/8B 分词器与处理器配置。
3. 按 [`checkpoints/shared/hub_views/README.zh-CN.md`](../../shared/hub_views/README.zh-CN.md) 建立 `alpamayo15/` 与 `alpamayo2/` 相对软链接。
