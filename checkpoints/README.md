[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# VAST-Sim Checkpoints

This directory stores the VAST-Sim naturalistic traffic prior checkpoint along with optional ego driving models, neural/world-model renderer weights, and shared foundation-model dependencies for 3D closed-loop evaluation in AlpaSim.

Large binary checkpoints are **not** included in this repository. Download only the models needed for your workflow:

- **Standalone WOMD traffic simulation & evaluation**: only [`vast_sim/womd/best_ema.ckpt`](vast_sim/womd/README.md) (~17.7 MB) is required.
- **AlpaSim 3D closed-loop evaluation**: requires `vast_sim/womd/best_ema.ckpt`, one renderer (`renderers/nurec/` or `renderers/omnidreams/`), and the selected ego policy under `ego/` (plus any shared dependencies listed below).

---

## Directory Overview

```text
checkpoints/
├── vast_sim/
│   └── womd/                      # VAST-Sim naturalistic traffic prior (best_ema.ckpt, 17.7 MB)
├── ego/
│   ├── Alpamayo-R1/               # nvidia/Alpamayo-R1-10B (~22.2 GB)
│   ├── Alpamayo-1.5/              # nvidia/Alpamayo-1.5-10B (~22.2 GB)
│   ├── Alpamayo2/                 # nvidia/Alpamayo2-Super + nvidia/Cosmos-Reason2-8B (~89.2 GB)
│   ├── DriveWAM/                  # chenchenshi/DriveWAM physicalai checkpoint (~12.5 GB)
│   ├── Qwen-Drive/                # Qwen/Qwen-Drive-1.0-4B (~13.8 GB)
│   ├── SimWAM/                    # H-EmbodVis/SimWAM PAI-AV checkpoint (~12.0 GB)
│   ├── TransFuser/                # AlpaSim TransFuser (model_0060.pth + config.json, ~249 MB)
│   └── VAVAM/                     # Valeo VaVAM + LlamaGen VQ tokenizer (~2.0 GB)
├── renderers/
│   ├── nurec/                     # NVIDIA PhysicalAI-AV NuRec USDZ scene (~1.9 GB)
│   └── omnidreams/                # OmniDreams distilled model + Cosmos-Reason1-7B + LightX2V (~20.8 GB)
├── shared/
│   ├── LingBot-VA/                # robbyant/lingbot-va-base VAE & T5 encoder (for DriveWAM, ~14.2 GB)
│   ├── Qwen3-VL-8B/               # Qwen/Qwen3-VL-8B-Instruct (for DriveWAM, ~17.5 GB)
│   ├── Wan2.2/                    # Wan-AI/Wan2.2-TI2V-5B VAE & T5 encoder (for SimWAM, ~14.2 GB)
│   ├── alpasim_hf_cache/          # Lightweight Qwen3-VL tokenizer/processor cache (~23 MB)
│   ├── ego_hf_cache/              # Hugging Face module/diffusers cache for extra ego models
│   └── hub_views/                 # Offline HF hub symlink views for Alpamayo 1.5 & Alpamayo 2
└── weights/                       # Compatibility relative symlinks to ego/ and shared/
```

---

## Complete Model Download Matrix

| Directory | Model / Asset | Upstream Source | Approx. Size | Required For | Detailed Guide |
|---|---|---|---:|---|---|
| `vast_sim/womd/` | VAST-Sim Natural Prior (4.38M, EMA) | [`Nova-chen151/VAST-Sim` Releases](https://github.com/Nova-chen151/VAST-Sim/releases) *(or train via `train.py`)* | 17.7 MB | All WOMD & AlpaSim runs | [Guide](vast_sim/womd/README.md) |
| `ego/Alpamayo-R1/` | Alpamayo-R1 (Alpamayo 1) 10B | [`nvidia/Alpamayo-R1-10B`](https://huggingface.co/nvidia/Alpamayo-R1-10B) | 22.2 GB | `--ego alpamayo-r1` | [Guide](ego/Alpamayo-R1/README.md) |
| `ego/Alpamayo-1.5/` | Alpamayo 1.5 10B | [`nvidia/Alpamayo-1.5-10B`](https://huggingface.co/nvidia/Alpamayo-1.5-10B) | 22.2 GB | `--ego alpamayo-1.5` | [Guide](ego/Alpamayo-1.5/README.md) |
| `ego/Alpamayo2/` | Alpamayo 2 Super + Cosmos-Reason2-8B | [`nvidia/Alpamayo2-Super`](https://huggingface.co/nvidia/Alpamayo2-Super), [`nvidia/Cosmos-Reason2-8B`](https://huggingface.co/nvidia/Cosmos-Reason2-8B) | 89.2 GB | `--ego alpamayo2` *(Cosmos-Reason2 also used by `alpamayo-1.5`)* | [Guide](ego/Alpamayo2/README.md) |
| `ego/DriveWAM/` | DriveWAM (PhysicalAI-AV) | [`chenchenshi/DriveWAM`](https://huggingface.co/chenchenshi/DriveWAM) | 12.5 GB | `--ego drivewam` | [Guide](ego/DriveWAM/README.md) |
| `ego/Qwen-Drive/` | Qwen-Drive-1.0-4B (SFT & RL) | [`Qwen/Qwen-Drive-1.0-4B`](https://huggingface.co/Qwen/Qwen-Drive-1.0-4B) | 13.8 GB | `--ego qwen-drive-sft`, `--ego qwen-drive-rl` | [Guide](ego/Qwen-Drive/README.md) |
| `ego/SimWAM/` | SimWAM (PhysicalAI-AV) | [`H-EmbodVis/SimWAM`](https://huggingface.co/H-EmbodVis/SimWAM) | 12.0 GB | `--ego simwam` | [Guide](ego/SimWAM/README.md) |
| `ego/TransFuser/` | TransFuser (AlpaSim LTFv6) | [`longpollehn/tfv6_navsim`](https://huggingface.co/longpollehn/tfv6_navsim) | 249 MB | `--ego transfuser` | [Guide](ego/TransFuser/README.md) |
| `ego/VAVAM/` | VaVAM + LlamaGen VQ Tokenizer | [`valeoai/VideoActionModel`](https://github.com/valeoai/VideoActionModel/releases) | 2.0 GB | `--ego vavam` | [Guide](ego/VAVAM/README.md) |
| `renderers/nurec/` | NuRec Scene USDZ (`31e55046-...`) | [`nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec) | 1.9 GB | `--renderer nurec` *(and scene geometry)* | [Guide](renderers/nurec/README.md) |
| `renderers/omnidreams/` | OmniDreams Distilled + Cosmos-Reason1-7B + LightX2V | [`nvidia/omni-dreams-models`](https://huggingface.co/nvidia/omni-dreams-models), [`nvidia/Cosmos-Reason1-7B`](https://huggingface.co/nvidia/Cosmos-Reason1-7B), [`lightx2v/Autoencoders`](https://huggingface.co/lightx2v/Autoencoders) | 20.8 GB | `--renderer omnidreams` | [Guide](renderers/omnidreams/README.md) |
| `shared/LingBot-VA/` | LingBot-VA Base (VAE + T5 + Tokenizer) | [`robbyant/lingbot-va-base`](https://huggingface.co/robbyant/lingbot-va-base) | 14.2 GB | `--ego drivewam` | [Guide](shared/LingBot-VA/README.md) |
| `shared/Qwen3-VL-8B/` | Qwen3-VL-8B-Instruct | [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | 17.5 GB | `--ego drivewam` | [Guide](shared/Qwen3-VL-8B/README.md) |
| `shared/Wan2.2/` | Wan2.2-TI2V-5B (VAE + UMT5-XXL) | [`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | 14.2 GB | `--ego simwam` | [Guide](shared/Wan2.2/README.md) |
| `shared/alpasim_hf_cache/` | Qwen3-VL 2B/8B Tokenizer/Processor Cache | [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), [`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | 23 MB | Alpamayo family in offline AlpaSim | [Guide](shared/alpasim_hf_cache/README.md) |
| `shared/ego_hf_cache/` | Extra Ego HF Cache | Auto-generated / offline mirror | <1 MB | `qwen-drive`, `simwam`, `drivewam` | [Guide](shared/ego_hf_cache/README.md) |
| `shared/hub_views/` | Offline HF Hub Symlink Views | Local relative symlinks (0 extra bytes) | — | `--ego alpamayo-1.5`, `--ego alpamayo2` | [Guide](shared/hub_views/README.md) |
| `weights/` | Compatibility Symlinks | Local relative symlinks (0 extra bytes) | — | `drivewam`, `qwen-drive-*`, `simwam` | [Guide](weights/README.md) |

---

## Prerequisites for Downloading

1. Install the Hugging Face CLI:
   ```bash
   pip install -U "huggingface_hub[cli]"
   ```
2. Log in with your Hugging Face token (required for gated NVIDIA models and datasets):
   ```bash
   huggingface-cli login
   ```
3. Accept the respective model/dataset license agreements on Hugging Face before downloading gated NVIDIA repositories (`nvidia/Alpamayo-*`, `nvidia/Cosmos-Reason*`, `nvidia/omni-dreams-models`, `nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`).

---

## Verification

After placing weights, verify standalone model loading or a specific AlpaSim renderer/ego combination from the repository root:

```bash
# Verify VAST-Sim naturalistic traffic prior
python scripts/check_environment.py \
  --checkpoint checkpoints/vast_sim/womd/best_ema.ckpt --device cuda:0

# Verify files for a specific AlpaSim closed-loop profile
python run_alpasim.py check --renderer nurec --ego alpamayo-r1 --files-only
python run_alpasim.py check --renderer omnidreams --ego alpamayo-r1 --files-only
```

> [!NOTE]
> Each third-party checkpoint is governed by its own upstream license. Downloading and using third-party weights must comply with the corresponding provider's terms.
