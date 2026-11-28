[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# OmniDreams / FlashDreams 容器（`runtime/omnidreams/`）

供 `--renderer omnidreams` 使用。

## 目标目录结构

```text
runtime/omnidreams/
└── flashdreams.sif        # FlashDreams Singularity 容器（约 8.0 GB）
```

请将基于 NVIDIA OmniDreams / FlashDreams 构建的 `flashdreams.sif` 镜像放置在此处。运行 OmniDreams 还需宿主机 NVIDIA 驱动 `>= 580` 以及 [`checkpoints/renderers/omnidreams/README.zh-CN.md`](../../checkpoints/renderers/omnidreams/README.zh-CN.md) 中列出的权重。
