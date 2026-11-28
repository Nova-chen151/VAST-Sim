[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# 3D 渲染器资产与权重（`checkpoints/renderers/`）

VAST-Sim 在 AlpaSim 闭环评测中支持两种视觉渲染后端：

| 子目录 | 渲染器 | 说明 | 约占空间 |
|---|---|---|---:|
| [`nurec/`](nurec/README.zh-CN.md) | **NuRec** | 神经 3D 重建场景 USDZ（`--renderer nurec` 及场景几何必需） | 1.93 GB |
| [`omnidreams/`](omnidreams/README.zh-CN.md) | **OmniDreams** | 单视角 30 FPS 蒸馏视频世界模型 + Cosmos-Reason1-7B + LightX2V 自动编码器 | 20.8 GB |
