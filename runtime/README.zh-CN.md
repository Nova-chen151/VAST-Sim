[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# 容器与离线运行环境（`runtime/`）

本目录用于存放通过 `run_alpasim.py` 运行 3D 闭环评测所需的 Singularity/Apptainer 容器镜像与离线 Python 运行环境。

如果仅运行 WOMD 数据预处理、训练、推理与本地 `fast_2025` 评测，**无需准备 `runtime/`**，直接使用 `bash scripts/install_environment.sh` 安装标准 Python 3.11 虚拟环境即可。

## 目录一览

| 子目录 | 用途 | 适用场景 |
|---|---|---|
| [`alpasim/`](alpasim/README.zh-CN.md) | AlpaSim 与 NuRec Singularity 容器（`alpasim-base-0.134.0.sif`、`nre-ga-26.04.sif`）、overlay 镜像与缓存 | 全部 `run_alpasim.py` 运行 |
| [`omnidreams/`](omnidreams/README.zh-CN.md) | OmniDreams / FlashDreams Singularity 容器（`flashdreams.sif`） | `--renderer omnidreams` |
| [`vast_python/`](vast_python/README.zh-CN.md) | AlpaSim 内 VAST-Sim 交通先验服务使用的 Python 3.11 环境 | 全部 `run_alpasim.py` 运行 |
| [`ego_deps/`](ego_deps/README.zh-CN.md) | 外部第三方主车服务（`qwen-drive`、`simwam`、`drivewam`、`transfuser`）的额外 Python 依赖 | 外部主车策略 |
| [`vast_cuda80/`](vast_cuda80/README.zh-CN.md) | 独立的 `sm_80`（A800/A100）PyG 与 Mamba CUDA 扩展覆盖层 | 在 NVIDIA Ampere（`sm_80`）GPU 上运行 |

完整配置流程请参阅 [`docs/alpasim.md`](../docs/alpasim.md)。
