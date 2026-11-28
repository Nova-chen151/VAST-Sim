[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# Alpamayo-R1（Alpamayo 1）权重（`checkpoints/ego/Alpamayo-R1/`）

供 `--ego alpamayo-r1` 在 `nurec` 和 `omnidreams` 渲染器下使用。

## 需要下载的模型

- **Hugging Face**：[`nvidia/Alpamayo-R1-10B`](https://huggingface.co/nvidia/Alpamayo-R1-10B) *（受限仓库，请先在页面同意 OpenMDW-1.1 许可）*
- **约占空间**：约 22.2 GB（5 个 safetensors 分片 + `model.safetensors.index.json` + `config.json`）

## 目标目录结构

```text
checkpoints/ego/Alpamayo-R1/
└── alpamayo1/
    └── Alpamayo-R1-10B/
        ├── config.json
        ├── model.safetensors.index.json
        ├── model-00001-of-00005.safetensors
        ├── ...
        └── model-00005-of-00005.safetensors
```

## 下载命令

```bash
huggingface-cli download nvidia/Alpamayo-R1-10B \
  --local-dir checkpoints/ego/Alpamayo-R1/alpamayo1/Alpamayo-R1-10B
```

## 附加依赖

- 需在 [`checkpoints/shared/alpasim_hf_cache/`](../../shared/alpasim_hf_cache/README.zh-CN.md) 准备离线分词器与处理器缓存。
- 在 AlpaSim 容器内运行时，`checkpoints/ego/Alpamayo-R1/` 会挂载为 `/mnt/drivers`，运行时可能自动创建空的 `transfuser/` 和 `vavam/` 挂载点；TransFuser 与 VaVAM 的实际权重分别位于 `checkpoints/ego/TransFuser/` 和 `checkpoints/ego/VAVAM/`。
