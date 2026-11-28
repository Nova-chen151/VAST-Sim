[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# 主车驾驶策略权重（`checkpoints/ego/`）

本目录存放 VAST-Sim 在 AlpaSim 3D 闭环评测（`run_alpasim.py`）中支持的 9 种主车策略权重，仅需下载计划评测的模型。

| 子目录 | `--ego` 参数 | 支持渲染器 | 上游来源 | 约占空间 |
|---|---|---|---|---:|
| [`Alpamayo-R1/`](Alpamayo-R1/README.zh-CN.md) | `alpamayo-r1` | NuRec、OmniDreams | [`nvidia/Alpamayo-R1-10B`](https://huggingface.co/nvidia/Alpamayo-R1-10B) | 22.2 GB |
| [`Alpamayo-1.5/`](Alpamayo-1.5/README.zh-CN.md) | `alpamayo-1.5` | NuRec、OmniDreams | [`nvidia/Alpamayo-1.5-10B`](https://huggingface.co/nvidia/Alpamayo-1.5-10B) | 22.2 GB |
| [`Alpamayo2/`](Alpamayo2/README.zh-CN.md) | `alpamayo2` | NuRec、OmniDreams | [`nvidia/Alpamayo2-Super`](https://huggingface.co/nvidia/Alpamayo2-Super) + [`nvidia/Cosmos-Reason2-8B`](https://huggingface.co/nvidia/Cosmos-Reason2-8B) | 89.2 GB |
| [`DriveWAM/`](DriveWAM/README.zh-CN.md) | `drivewam` | NuRec、OmniDreams | [`chenchenshi/DriveWAM`](https://huggingface.co/chenchenshi/DriveWAM) | 12.5 GB |
| [`Qwen-Drive/`](Qwen-Drive/README.zh-CN.md) | `qwen-drive-sft`、`qwen-drive-rl` | NuRec | [`Qwen/Qwen-Drive-1.0-4B`](https://huggingface.co/Qwen/Qwen-Drive-1.0-4B) | 13.8 GB |
| [`SimWAM/`](SimWAM/README.zh-CN.md) | `simwam` | NuRec、OmniDreams | [`H-EmbodVis/SimWAM`](https://huggingface.co/H-EmbodVis/SimWAM) | 12.0 GB |
| [`TransFuser/`](TransFuser/README.zh-CN.md) | `transfuser` | NuRec | [`longpollehn/tfv6_navsim`](https://huggingface.co/longpollehn/tfv6_navsim) | 249 MB |
| [`VAVAM/`](VAVAM/README.zh-CN.md) | `vavam` | NuRec、OmniDreams | [`valeoai/VideoActionModel`](https://github.com/valeoai/VideoActionModel/releases) | 2.0 GB |

> [!TIP]
> `drivewam`、`qwen-drive-*` 和 `simwam` 还需在 [`checkpoints/weights/`](../weights/README.zh-CN.md) 下建立兼容软链接，并在 [`checkpoints/shared/`](../shared/README.zh-CN.md) 下载对应共享底座权重。
> `alpamayo-1.5` 与 `alpamayo2` 还需配置 [`checkpoints/shared/hub_views/`](../shared/hub_views/README.zh-CN.md) 下的离线 HF hub 软链接视图。
