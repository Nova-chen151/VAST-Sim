[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# VAST-Sim 权重目录说明

本目录用于存放 VAST-Sim 自然交通先验权重，以及 AlpaSim 3D 闭环评测所需的主车驾驶策略、神经/世界模型渲染器权重和共享底座依赖。

本仓库**不包含**大体积模型权重文件，请根据实际运行场景按需下载：

- **仅运行 WOMD 独立交通仿真与评测**：只需准备 [`vast_sim/womd/best_ema.ckpt`](vast_sim/womd/README.zh-CN.md)（约 17.7 MB）。
- **运行 AlpaSim 3D 闭环评测**：需要准备 `vast_sim/womd/best_ema.ckpt`、任选一种渲染器（`renderers/nurec/` 或 `renderers/omnidreams/`）以及所选主车策略（`ego/` 及对应的共享依赖）。

---

## 目录结构

```text
checkpoints/
├── vast_sim/
│   └── womd/                      # VAST-Sim 自然交通先验（best_ema.ckpt，17.7 MB）
├── ego/
│   ├── Alpamayo-R1/               # nvidia/Alpamayo-R1-10B（约 22.2 GB）
│   ├── Alpamayo-1.5/              # nvidia/Alpamayo-1.5-10B（约 22.2 GB）
│   ├── Alpamayo2/                 # nvidia/Alpamayo2-Super + nvidia/Cosmos-Reason2-8B（约 89.2 GB）
│   ├── DriveWAM/                  # chenchenshi/DriveWAM physicalai 检查点（约 12.5 GB）
│   ├── Qwen-Drive/                # Qwen/Qwen-Drive-1.0-4B（约 13.8 GB）
│   ├── SimWAM/                    # H-EmbodVis/SimWAM PAI-AV 检查点（约 12.0 GB）
│   ├── TransFuser/                # AlpaSim TransFuser（model_0060.pth + config.json，约 249 MB）
│   └── VAVAM/                     # Valeo VaVAM + LlamaGen VQ 编解码器（约 2.0 GB）
├── renderers/
│   ├── nurec/                     # NVIDIA PhysicalAI-AV NuRec USDZ 场景（约 1.9 GB）
│   └── omnidreams/                # OmniDreams 蒸馏模型 + Cosmos-Reason1-7B + LightX2V（约 20.8 GB）
├── shared/
│   ├── LingBot-VA/                # robbyant/lingbot-va-base VAE 与 T5 编码器（DriveWAM 依赖，约 14.2 GB）
│   ├── Qwen3-VL-8B/               # Qwen/Qwen3-VL-8B-Instruct（DriveWAM 依赖，约 17.5 GB）
│   ├── Wan2.2/                    # Wan-AI/Wan2.2-TI2V-5B VAE 与 T5 编码器（SimWAM 依赖，约 14.2 GB）
│   ├── alpasim_hf_cache/          # 轻量 Qwen3-VL 分词器与处理器缓存（约 23 MB）
│   ├── ego_hf_cache/              # 外部主车服务的 Hugging Face 模块/diffusers 缓存
│   └── hub_views/                 # Alpamayo 1.5 与 Alpamayo 2 离线 HF hub 软链接视图
└── weights/                       # 指向 ego/ 与 shared/ 的兼容相对软链接
```

---

## 完整模型下载对照表

| 目录 | 模型 / 资产 | 上游来源 | 约占空间 | 用途 | 详细指南 |
|---|---|---|---:|---|---|
| `vast_sim/womd/` | VAST-Sim 自然交通先验（4.38M，EMA） | [`Nova-chen151/VAST-Sim` Releases](https://github.com/Nova-chen151/VAST-Sim/releases) *（或通过 `train.py` 训练导出）* | 17.7 MB | 全部 WOMD 与 AlpaSim 运行 | [指南](vast_sim/womd/README.zh-CN.md) |
| `ego/Alpamayo-R1/` | Alpamayo-R1（Alpamayo 1）10B | [`nvidia/Alpamayo-R1-10B`](https://huggingface.co/nvidia/Alpamayo-R1-10B) | 22.2 GB | `--ego alpamayo-r1` | [指南](ego/Alpamayo-R1/README.zh-CN.md) |
| `ego/Alpamayo-1.5/` | Alpamayo 1.5 10B | [`nvidia/Alpamayo-1.5-10B`](https://huggingface.co/nvidia/Alpamayo-1.5-10B) | 22.2 GB | `--ego alpamayo-1.5` | [指南](ego/Alpamayo-1.5/README.zh-CN.md) |
| `ego/Alpamayo2/` | Alpamayo 2 Super + Cosmos-Reason2-8B | [`nvidia/Alpamayo2-Super`](https://huggingface.co/nvidia/Alpamayo2-Super)、[`nvidia/Cosmos-Reason2-8B`](https://huggingface.co/nvidia/Cosmos-Reason2-8B) | 89.2 GB | `--ego alpamayo2` *（Cosmos-Reason2 亦供 `alpamayo-1.5` 使用）* | [指南](ego/Alpamayo2/README.zh-CN.md) |
| `ego/DriveWAM/` | DriveWAM（PhysicalAI-AV） | [`chenchenshi/DriveWAM`](https://huggingface.co/chenchenshi/DriveWAM) | 12.5 GB | `--ego drivewam` | [指南](ego/DriveWAM/README.zh-CN.md) |
| `ego/Qwen-Drive/` | Qwen-Drive-1.0-4B（SFT & RL） | [`Qwen/Qwen-Drive-1.0-4B`](https://huggingface.co/Qwen/Qwen-Drive-1.0-4B) | 13.8 GB | `--ego qwen-drive-sft`、`--ego qwen-drive-rl` | [指南](ego/Qwen-Drive/README.zh-CN.md) |
| `ego/SimWAM/` | SimWAM（PhysicalAI-AV） | [`H-EmbodVis/SimWAM`](https://huggingface.co/H-EmbodVis/SimWAM) | 12.0 GB | `--ego simwam` | [指南](ego/SimWAM/README.zh-CN.md) |
| `ego/TransFuser/` | TransFuser（AlpaSim LTFv6） | [`longpollehn/tfv6_navsim`](https://huggingface.co/longpollehn/tfv6_navsim) | 249 MB | `--ego transfuser` | [指南](ego/TransFuser/README.zh-CN.md) |
| `ego/VAVAM/` | VaVAM + LlamaGen VQ 编解码器 | [`valeoai/VideoActionModel`](https://github.com/valeoai/VideoActionModel/releases) | 2.0 GB | `--ego vavam` | [指南](ego/VAVAM/README.zh-CN.md) |
| `renderers/nurec/` | NuRec 场景 USDZ（`31e55046-...`） | [`nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec) | 1.9 GB | `--renderer nurec` *（及场景几何）* | [指南](renderers/nurec/README.zh-CN.md) |
| `renderers/omnidreams/` | OmniDreams 蒸馏版 + Cosmos-Reason1-7B + LightX2V | [`nvidia/omni-dreams-models`](https://huggingface.co/nvidia/omni-dreams-models)、[`nvidia/Cosmos-Reason1-7B`](https://huggingface.co/nvidia/Cosmos-Reason1-7B)、[`lightx2v/Autoencoders`](https://huggingface.co/lightx2v/Autoencoders) | 20.8 GB | `--renderer omnidreams` | [指南](renderers/omnidreams/README.zh-CN.md) |
| `shared/LingBot-VA/` | LingBot-VA Base（VAE + T5 + 分词器） | [`robbyant/lingbot-va-base`](https://huggingface.co/robbyant/lingbot-va-base) | 14.2 GB | `--ego drivewam` | [指南](shared/LingBot-VA/README.zh-CN.md) |
| `shared/Qwen3-VL-8B/` | Qwen3-VL-8B-Instruct | [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | 17.5 GB | `--ego drivewam` | [指南](shared/Qwen3-VL-8B/README.zh-CN.md) |
| `shared/Wan2.2/` | Wan2.2-TI2V-5B（VAE + UMT5-XXL） | [`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | 14.2 GB | `--ego simwam` | [指南](shared/Wan2.2/README.zh-CN.md) |
| `shared/alpasim_hf_cache/` | Qwen3-VL 2B/8B 分词器与处理器缓存 | [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)、[`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | 23 MB | Alpamayo 系列离线 AlpaSim 运行 | [指南](shared/alpasim_hf_cache/README.zh-CN.md) |
| `shared/ego_hf_cache/` | 外部主车 HF 缓存 | 自动生成 / 离线镜像 | <1 MB | `qwen-drive`、`simwam`、`drivewam` | [指南](shared/ego_hf_cache/README.zh-CN.md) |
| `shared/hub_views/` | 离线 HF Hub 软链接视图 | 本地相对软链接（不占额外空间） | — | `--ego alpamayo-1.5`、`--ego alpamayo2` | [指南](shared/hub_views/README.zh-CN.md) |
| `weights/` | 兼容路径软链接 | 本地相对软链接（不占额外空间） | — | `drivewam`、`qwen-drive-*`、`simwam` | [指南](weights/README.zh-CN.md) |

---

## 下载前准备

1. 安装 Hugging Face CLI：
   ```bash
   pip install -U "huggingface_hub[cli]"
   ```
2. 登录 Hugging Face 账号（受限 NVIDIA 模型与数据集必需）：
   ```bash
   huggingface-cli login
   ```
3. 在 Hugging Face 对应模型/数据集页面同意 NVIDIA 许可协议（`nvidia/Alpamayo-*`、`nvidia/Cosmos-Reason*`、`nvidia/omni-dreams-models`、`nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`）。

---

## 完整性校验

权重放置完成后，可在仓库根目录校验模型加载或指定闭环配置的文件完整性：

```bash
# 校验 VAST-Sim 自然交通先验权重
python scripts/check_environment.py \
  --checkpoint checkpoints/vast_sim/womd/best_ema.ckpt --device cuda:0

# 校验指定 AlpaSim 闭环配置所需文件
python run_alpasim.py check --renderer nurec --ego alpamayo-r1 --files-only
python run_alpasim.py check --renderer omnidreams --ego alpamayo-r1 --files-only
```

> [!NOTE]
> 各第三方模型权重均受其上游许可协议约束，下载与使用须遵守对应提供方的条款。
