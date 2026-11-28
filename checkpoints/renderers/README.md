[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# 3D Renderer Assets & Checkpoints (`checkpoints/renderers/`)

VAST-Sim supports two visual rendering backends in AlpaSim closed-loop evaluation:

| Subdirectory | Renderer | Description | Approx. Size |
|---|---|---|---:|
| [`nurec/`](nurec/README.md) | **NuRec** | Neural 3D reconstruction scene USDZ (required by `--renderer nurec` and scene geometry) | 1.93 GB |
| [`omnidreams/`](omnidreams/README.md) | **OmniDreams** | Single-view 30 FPS distilled video world model + Cosmos-Reason1-7B + LightX2V autoencoders | 20.8 GB |
