[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# VaVAM 权重（`checkpoints/ego/VAVAM/`）

供 `--ego vavam` 在 `nurec` 和 `omnidreams` 渲染器下使用。

## 需要下载的模型

- **上游发布页**：[`valeoai/VideoActionModel` Releases](https://github.com/valeoai/VideoActionModel/releases) *（VaViM / VaVAM 策略权重及 LlamaGen VQ 分词器）*
- **约占空间**：约 2.04 GB

## 目标目录结构

```text
checkpoints/ego/VAVAM/
├── VAM_width_1024_pretrained_139k.pt       # （约 1.75 GB，VaVAM 策略检查点）
├── VQ_ds16_16384_llamagen_encoder.jit      # （约 118 MB，VQ 分词编码器）
└── VQ_ds16_16384_llamagen_decoder.jit      # （约 170 MB，VQ 分词解码器）
```

请从 [`valeoai/VideoActionModel` Releases](https://github.com/valeoai/VideoActionModel/releases)（或 [`NVlabs/alpasim`](https://github.com/NVlabs/alpasim) 的主车下载脚本）获取以上 3 个文件，并直接放置于 `checkpoints/ego/VAVAM/` 目录下。
