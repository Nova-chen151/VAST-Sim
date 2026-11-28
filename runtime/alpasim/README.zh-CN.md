[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# AlpaSim 与 NuRec 容器镜像（`runtime/alpasim/`）

所有 `run_alpasim.py` 闭环仿真均需准备本目录。

## 目标目录结构

```text
runtime/alpasim/
├── containers/
│   ├── alpasim-base-0.134.0.sif            # AlpaSim v0.134.0 基础容器（约 11.4 GB）
│   └── nre-ga-26.04.sif                    # NVIDIA NuRec 渲染容器（约 12.1 GB，--renderer nurec 必需）
├── cache/
│   ├── alpasim-base-root-overlay.img       # 容器只读 overlay 镜像
│   └── python-overrides/casadi-3.7.2/      # 控制器所需的原生 CasADi 覆盖包
├── uv/                                     # 离线 uv 运行缓存
├── alpasim-source/
│   └── data/drivers -> ../../../checkpoints/ego/Alpamayo-R1
└── hf_cache -> ../../checkpoints/shared/alpasim_hf_cache
```

请按照上游 [NVlabs/alpasim](https://github.com/NVlabs/alpasim)（v0.134.0）文档拉取或构建 AlpaSim 与 NuRec 容器，并转换为 Singularity `.sif` 格式放置于对应路径。
