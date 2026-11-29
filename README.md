[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

<div id="top" align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Nova-chen151/VAST-Sim/main/assets/logo/vast_sim_logo_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Nova-chen151/VAST-Sim/main/assets/logo/vast_sim_logo.svg">
  <img src="https://raw.githubusercontent.com/Nova-chen151/VAST-Sim/main/assets/logo/vast_sim_logo.svg" alt="VAST-Sim" width="72%">
</picture>

### *From Realistic to Adversarial: Diverse Traffic Scenario Generation for End-to-End Autonomous Driving Testing*

[![Paper](https://img.shields.io/badge/Paper-Coming_Soon-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](#)
[![Project Page](https://img.shields.io/badge/Project_Page-VAST--Sim-5F259F?style=for-the-badge&logo=homepage&logoColor=white)](https://nova-chen151.github.io/VAST-Sim/)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-Guide-ffc107?style=for-the-badge&logo=huggingface&logoColor=white)](https://github.com/Nova-chen151/VAST-Sim/blob/main/checkpoints/README.md)
[![License](https://img.shields.io/badge/LICENSE-Apache--2.0-019B8F?style=for-the-badge&logo=apache&logoColor=white)](https://github.com/Nova-chen151/VAST-Sim/blob/main/LICENSE)


<img src="https://raw.githubusercontent.com/Nova-chen151/VAST-Sim/main/assets/overview.png" alt="Overview of VAST-Sim" width="100%" />

</div>


## 🔥 Highlights

- 🏗️ A kinematics-aware interactive Mamba flow model that learns a naturalistic traffic prior for diverse and physically plausible multi-agent trajectory generation.
- 🚀 A prior-constrained adversarial alignment paradigm that jointly balances traffic realism, interaction diversity, and adversarial effectiveness for autonomous driving testing.
- 🔬 A unified closed-loop simulation pipeline built on [AlpaSim](https://github.com/NVlabs/alpasim) with NuRec and OmniDreams rendering backends to evaluate vision-based end-to-end driving policies.

## 📢 News

- **`[2026/11]`** Released the VAST-Sim naturalistic traffic prior codebase and the AlpaSim closed-loop 3D evaluation (NuRec & OmniDreams).

---

## 📌 Table of Contents

- 🎯 [Getting Started](#-getting-started)
- 📦 [Checkpoints & Data Preparation](#-checkpoints--data-preparation)
  - [1. Prepare Checkpoints](#1-prepare-checkpoints)
  - [2. Prepare WOMD Data](#2-prepare-womd-data)
- ⚙️ [Training & EMA Export](#-training--ema-export)
- 🔍 [Inference & Evaluation](#-inference--evaluation)
  - [Trajectory Sampling](#trajectory-sampling)
  - [WOSAC Evaluation](#wosac-evaluation)
- 🌐 [3D Closed-Loop Evaluation (AlpaSim)](#-3d-closed-loop-evaluation-alpasim)
  - [Demo Videos](#demo-videos)
  - [Running Closed-Loop Rollouts](#running-closed-loop-rollouts)
- ❤️ [Acknowledgements](#-acknowledgements)
- ⭐ [License](#-license)

---

## 🎯 Getting Started

### 1. Clone Repository

```bash
git clone https://github.com/Nova-chen151/VAST-Sim.git
cd VAST-Sim
```

### 2. Create Environment

VAST-Sim is validated on **Linux x86_64**, **Python 3.11**, **PyTorch 2.4.1 + CUDA 12.1**, PyG (`torch-scatter`, `torch-cluster`), and `mamba-ssm==2.2.6.post3`. Ensure CUDA 12.1 (`nvcc`) and a compatible C++ compiler are loaded before running:

```bash
bash scripts/install_environment.sh
source .venv/bin/activate
python scripts/check_environment.py
```

For custom venv paths or installing the separate Ampere (`sm_80` / A800) CUDA extension overlay, see [`docs/install.md`](https://github.com/Nova-chen151/VAST-Sim/blob/main/docs/install.md).

### 3. Quick Smoke Check (No GPU / Weights Required)

```bash
python3 run_alpasim.py list
python3 -m unittest discover -s tests -v
```

---

## 📦 Checkpoints & Data Preparation

### 1. Prepare Checkpoints

Large model weights and Singularity containers are not stored in this repository. Every directory under [`checkpoints/`](https://github.com/Nova-chen151/VAST-Sim/blob/main/checkpoints/README.md) and [`runtime/`](https://github.com/Nova-chen151/VAST-Sim/blob/main/runtime/README.md) contains its own `README.md` specifying the exact upstream Hugging Face repository, revision, required files, and download commands.

- **Standalone WOMD traffic simulation**: only requires [`checkpoints/vast_sim/womd/best_ema.ckpt`](https://github.com/Nova-chen151/VAST-Sim/blob/main/checkpoints/vast_sim/womd/README.md) (~17.7 MB).
- **AlpaSim 3D closed-loop evaluation**: additionally requires a renderer (`nurec` or `omnidreams`), the chosen ego policy under `checkpoints/ego/`, any shared backbones under `checkpoints/shared/`, compatibility symlinks under `checkpoints/weights/`, and containers under `runtime/`.

```text
VAST-Sim/
├── assets/
│   ├── logo/                           # Light & dark animated SVG logos
│   ├── overview.png                    # Framework overview diagram
│   ├── womd_stats.yaml                 # Action normalization statistics (bundled)
│   ├── scenes/                         # Prepared example scene metadata & BEV map (bundled)
│   ├── gifs/                           # Lightweight closed-loop demo GIF previews
│   └── videos/                         # Full-resolution multi-view + BEV demo videos
├── checkpoints/                        # Model weights (see checkpoints/README.md)
│   ├── vast_sim/womd/                  # VAST-Sim naturalistic prior (best_ema.ckpt)
│   ├── ego/                            # 9 ego policy models (Alpamayo, Qwen-Drive, WAMs, etc.)
│   ├── renderers/                      # NuRec USDZ & OmniDreams world-model weights
│   ├── shared/                         # Shared backbones (LingBot-VA, Qwen3-VL-8B, Wan2.2, caches)
│   └── weights/                        # Compatibility relative symlinks
├── configs/
│   ├── vast.json                       # VAST-Sim model & sampling configuration
│   └── alpasim/                        # 15 pinned NuRec / OmniDreams closed-loop profiles
├── docs/                               # Installation, AlpaSim, and license documentation
├── integrations/alpasim/               # AlpaSim adapter, Slurm launcher & BEV/camera exporter
├── runtime/                            # Containers & offline Python runtimes (see runtime/README.md)
├── scripts/                            # Environment setup, checks & Ampere overlay utilities
├── tests/                              # Unit and contract test suite
├── third_party/                        # Vendored AlpaSim, OmniDreams, ego adapters & TrajTok evaluator
│   └── wosac_fast_eval_tool/           # PyTorch WOSAC 2025 evaluator (from TrajTok)
├── vast/                               # Core VAST-Sim model, Mamba layers, datamodules & runtime
├── preprocess.py                       # Raw WOMD → history-only inference caches
├── train.py                            # Naturalistic traffic prior training
├── export_checkpoint.py                # Training checkpoint → materialized EMA inference checkpoint
├── infer.py                            # Joint multi-agent trajectory generation
├── evaluate.py                         # Local WOSAC 2025 realism evaluation
└── run_alpasim.py                      # Unified AlpaSim closed-loop entry point
```

Verify the loaded VAST-Sim checkpoint:

```bash
python scripts/check_environment.py --checkpoint checkpoints/vast_sim/womd/best_ema.ckpt --device cuda:0
```

### 2. Prepare WOMD Data

Download the [Waymo Open Motion Dataset (WOMD)](https://waymo.com/open/data/motion/) (uncompressed Scenario TFRecords) separately under your data directory.

#### Inference Caches (History & Map Only)

```bash
python preprocess.py --input /path/to/womd/validation --output data/history
```

Supports raw Scenario `.pb`, TFRecord shards, or directories. Outputs 11-frame history caches with static road edges and dynamic map states.

#### Training & Evaluation Caches (with Independent Validation GT)

Ensure `/path/to/raw_womd` contains `training/` and `validation/` subdirectories:

```bash
python -m vast.data_preprocess --input_dir /path/to/raw_womd --output_dir data/cache --split training
python -m vast.data_preprocess --input_dir /path/to/raw_womd --output_dir data/cache --split validation
```

This creates `data/cache/training/`, `data/cache/validation/`, and `data/cache/validation_gt/`.

---

## ⚙️ Training & EMA Export

### Train Naturalistic Prior

Train on 8 GPUs (batch size `4` per GPU, 32 epochs):

```bash
python train.py --train-cache data/cache/training --val-cache data/cache/validation --gt-dir data/cache/validation_gt --output outputs/train --devices 8 --epochs 32 --batch-size 4 --workers 4 --seed 2027
```

Resume from a full training checkpoint (`last.ckpt`):

```bash
python train.py --train-cache data/cache/training --val-cache data/cache/validation --gt-dir data/cache/validation_gt --output outputs/train --devices 8 --epochs 32 --resume outputs/train/checkpoints/last.ckpt
```

### Export Materialized EMA Checkpoint

Convert a full training checkpoint into a portable inference-only EMA checkpoint:

```bash
python export_checkpoint.py --input outputs/train/checkpoints/<best_checkpoint>.ckpt --output checkpoints/vast_sim/womd/best_ema.ckpt
```

---

## 🔍 Inference & Evaluation

### Synthetic Smoke Test

Generate a self-contained synthetic demo scenario and run inference:

```bash
python examples/make_synthetic.py
python infer.py --input examples/input/synthetic_demo.pkl --output outputs/synthetic --checkpoint checkpoints/vast_sim/womd/best_ema.ckpt --device cuda:0 --seed 2027
```

### Trajectory Sampling

```bash
python infer.py --input data/history --output outputs/womd --checkpoint checkpoints/vast_sim/womd/best_ema.ckpt --device cuda:0 --seed 2027
```

### WOSAC Evaluation

Evaluation uses the GPU-accelerated PyTorch WOSAC 2025 evaluator under [`third_party/wosac_fast_eval_tool/`](https://github.com/Nova-chen151/VAST-Sim/blob/main/third_party/wosac_fast_eval_tool/README.md), adapted from [TrajTok](https://github.com/Thinklab-SJTU/TrajTok):

```bash
python evaluate.py --predictions outputs/womd --gt-dir data/cache/validation_gt --output outputs/womd_metrics.json --device cuda:0
```

---

## 🌐 3D Closed-Loop Evaluation (AlpaSim)

In closed-loop 3D evaluation, **VAST-Sim** drives surrounding traffic agents while a selected end-to-end policy controls the ego vehicle from rendered camera observations (using either **NuRec** or **OmniDreams**).

### Demo Videos

<table>
  <tr>
    <td align="center">
      <img src="https://raw.githubusercontent.com/Nova-chen151/VAST-Sim/main/assets/gifs/nurec_alpamayo-r1.gif" alt="Alpamayo-R1 on NuRec" width="100%" /><br/>
      <b>NuRec × Alpamayo-R1</b> (<a href="https://github.com/Nova-chen151/VAST-Sim/blob/main/assets/videos/NuRec/alpamayo-r1_4views_bev.mp4">MP4</a>)
    </td>
    <td align="center">
      <img src="https://raw.githubusercontent.com/Nova-chen151/VAST-Sim/main/assets/gifs/nurec_alpamayo2.gif" alt="Alpamayo2 on NuRec" width="100%" /><br/>
      <b>NuRec × Alpamayo2</b> (<a href="https://github.com/Nova-chen151/VAST-Sim/blob/main/assets/videos/NuRec/alpamayo2_4views_bev.mp4">MP4</a>)
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="https://raw.githubusercontent.com/Nova-chen151/VAST-Sim/main/assets/gifs/omnidreams_alpamayo-r1.gif" alt="Alpamayo-R1 on OmniDreams" width="100%" /><br/>
      <b>OmniDreams × Alpamayo-R1</b> (<a href="https://github.com/Nova-chen151/VAST-Sim/blob/main/assets/videos/OmniDreams/alpamayo-r1_4views_bev.mp4">MP4</a>)
    </td>
    <td align="center">
      <img src="https://raw.githubusercontent.com/Nova-chen151/VAST-Sim/main/assets/gifs/omnidreams_alpamayo2.gif" alt="Alpamayo2 on OmniDreams" width="100%" /><br/>
      <b>OmniDreams × Alpamayo2</b> (<a href="https://github.com/Nova-chen151/VAST-Sim/blob/main/assets/videos/OmniDreams/alpamayo2_4views_bev.mp4">MP4</a>)
    </td>
  </tr>
</table>

Full-resolution multi-view + BEV videos for all policies are available under [`assets/videos/NuRec/`](https://github.com/Nova-chen151/VAST-Sim/blob/main/assets/videos/NuRec/README.md) and [`assets/videos/OmniDreams/`](https://github.com/Nova-chen151/VAST-Sim/blob/main/assets/videos/OmniDreams/README.md).

### Running Closed-Loop Rollouts

```bash
python run_alpasim.py list
python run_alpasim.py check --renderer nurec --ego alpamayo-r1 --files-only
python run_alpasim.py check --renderer omnidreams --ego alpamayo-r1 --files-only
python run_alpasim.py run --renderer nurec --ego alpamayo-r1 --out outputs/alpasim/nurec_r1 --smoke --account YOUR_ACCOUNT
python run_alpasim.py run --renderer omnidreams --ego alpamayo-r1 --out outputs/alpasim/omni_r1 --account YOUR_ACCOUNT
python run_alpasim.py export --run outputs/alpasim/omni_r1
```

Use `--allocated` to run synchronously inside an existing Slurm allocation or `--prepare-only` to generate manifests without submitting. See [`docs/alpasim.md`](https://github.com/Nova-chen151/VAST-Sim/blob/main/docs/alpasim.md) for GPU requirements, renderer clocks, and troubleshooting.

---

## ❤️ Acknowledgements

We gratefully acknowledge the open-source projects and model ecosystems that make this work possible:

- [SMART](https://github.com/rainmaker22/SMART) | [CAT-K](https://github.com/NVlabs/cat-k) | [TrajTok](https://github.com/Thinklab-SJTU/TrajTok) | [Mamba](https://github.com/state-spaces/mamba) | [Waymo Open Dataset](https://github.com/waymo-research/waymo-open-dataset)
- [AlpaSim](https://github.com/NVlabs/alpasim) | [NVIDIA PhysicalAI-AV NuRec](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec) | [OmniDreams](https://huggingface.co/nvidia/omni-dreams-models)
- [Alpamayo](https://github.com/NVlabs/alpamayo) | [Qwen-Drive](https://github.com/QwenLM/Qwen-Drive-1.0) | [DriveWAM](https://github.com/chenshi3/DriveWAM) | [SimWAM](https://github.com/H-EmbodVis/SimWAM) | [VaVAM](https://github.com/valeoai/VideoActionModel) | [TransFuser](https://huggingface.co/longpollehn/tfv6_navsim)

---

## ⭐ License

The original VAST-Sim codebase in this repository is released under the [Apache-2.0 License](https://github.com/Nova-chen151/VAST-Sim/blob/main/LICENSE). Third-party components, datasets, model weights, and inherited files with file-level license headers retain their respective upstream terms; see [`docs/license_notes.md`](https://github.com/Nova-chen151/VAST-Sim/blob/main/docs/license_notes.md) for details.
