[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# Ego Driving Policy Checkpoints (`checkpoints/ego/`)

This directory holds checkpoints for the 9 ego driving policy profiles supported in VAST-Sim's AlpaSim 3D closed-loop evaluation (`run_alpasim.py`). You only need to download the ego model(s) you plan to evaluate.

| Subdirectory | `--ego` Profile(s) | Renderers | Upstream Source | Approx. Size |
|---|---|---|---|---:|
| [`Alpamayo-R1/`](Alpamayo-R1/README.md) | `alpamayo-r1` | NuRec, OmniDreams | [`nvidia/Alpamayo-R1-10B`](https://huggingface.co/nvidia/Alpamayo-R1-10B) | 22.2 GB |
| [`Alpamayo-1.5/`](Alpamayo-1.5/README.md) | `alpamayo-1.5` | NuRec, OmniDreams | [`nvidia/Alpamayo-1.5-10B`](https://huggingface.co/nvidia/Alpamayo-1.5-10B) | 22.2 GB |
| [`Alpamayo2/`](Alpamayo2/README.md) | `alpamayo2` | NuRec, OmniDreams | [`nvidia/Alpamayo2-Super`](https://huggingface.co/nvidia/Alpamayo2-Super) + [`nvidia/Cosmos-Reason2-8B`](https://huggingface.co/nvidia/Cosmos-Reason2-8B) | 89.2 GB |
| [`DriveWAM/`](DriveWAM/README.md) | `drivewam` | NuRec, OmniDreams | [`chenchenshi/DriveWAM`](https://huggingface.co/chenchenshi/DriveWAM) | 12.5 GB |
| [`Qwen-Drive/`](Qwen-Drive/README.md) | `qwen-drive-sft`, `qwen-drive-rl` | NuRec | [`Qwen/Qwen-Drive-1.0-4B`](https://huggingface.co/Qwen/Qwen-Drive-1.0-4B) | 13.8 GB |
| [`SimWAM/`](SimWAM/README.md) | `simwam` | NuRec, OmniDreams | [`H-EmbodVis/SimWAM`](https://huggingface.co/H-EmbodVis/SimWAM) | 12.0 GB |
| [`TransFuser/`](TransFuser/README.md) | `transfuser` | NuRec | [`longpollehn/tfv6_navsim`](https://huggingface.co/longpollehn/tfv6_navsim) | 249 MB |
| [`VAVAM/`](VAVAM/README.md) | `vavam` | NuRec, OmniDreams | [`valeoai/VideoActionModel`](https://github.com/valeoai/VideoActionModel/releases) | 2.0 GB |

> [!TIP]
> `drivewam`, `qwen-drive-*`, and `simwam` also require the compatibility symlinks under [`checkpoints/weights/`](../weights/README.md) and their shared backbones under [`checkpoints/shared/`](../shared/README.md).
> `alpamayo-1.5` and `alpamayo2` also require the offline HF hub views under [`checkpoints/shared/hub_views/`](../shared/hub_views/README.md).
