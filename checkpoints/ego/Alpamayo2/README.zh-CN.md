[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# Alpamayo 2 Super 与 Cosmos-Reason2-8B 权重（`checkpoints/ego/Alpamayo2/`）

供 `--ego alpamayo2` 在 `nurec` 和 `omnidreams` 渲染器下使用（其中 `nvidia/Cosmos-Reason2-8B` 同时供 `--ego alpamayo-1.5` 共享）。

## 需要下载的模型

1. **Alpamayo 2 Super（34B）**
   - **Hugging Face**：[`nvidia/Alpamayo2-Super`](https://huggingface.co/nvidia/Alpamayo2-Super) *（受限仓库，OpenMDW-1.1 许可）*
   - **约占空间**：约 71.6 GB（15 个 safetensors 分片 + index、配置与分词器文件）
2. **Cosmos-Reason2-8B**
   - **Hugging Face**：[`nvidia/Cosmos-Reason2-8B`](https://huggingface.co/nvidia/Cosmos-Reason2-8B) *（受限仓库，NVIDIA Open Model License）*
   - **固定 Revision**：`a9fae2cf89dc64db96b12860417f0eb403013bb9`
   - **约占空间**：约 17.5 GB（4 个 safetensors 分片 + index、配置与分词器文件）

## 目标目录结构

```text
checkpoints/ego/Alpamayo2/
├── models--nvidia--Alpamayo2-Super/
│   ├── config.json
│   ├── model.safetensors.index.json
│   ├── model-00001-of-00015.safetensors
│   ├── ...
│   └── model-00015-of-00015.safetensors
└── models--nvidia--Cosmos-Reason2-8B/
    ├── config.json
    ├── model.safetensors.index.json
    ├── model-00001-of-00004.safetensors
    ├── ...
    └── model-00004-of-00004.safetensors
```

## 下载命令

```bash
huggingface-cli download nvidia/Alpamayo2-Super \
  --local-dir checkpoints/ego/Alpamayo2/models--nvidia--Alpamayo2-Super

huggingface-cli download nvidia/Cosmos-Reason2-8B \
  --revision a9fae2cf89dc64db96b12860417f0eb403013bb9 \
  --local-dir checkpoints/ego/Alpamayo2/models--nvidia--Cosmos-Reason2-8B
```

## 附加说明

请按 [`checkpoints/shared/hub_views/README.zh-CN.md`](../../shared/hub_views/README.zh-CN.md) 建立 `alpamayo2/` 软链接以便离线解析 `nvidia/Cosmos-Reason2-8B`。AlpaSim 默认为 `alpamayo2` 申请 `2 × A800` GPU。
