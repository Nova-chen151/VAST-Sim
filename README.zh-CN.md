[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

<div id="top" align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Nova-chen151/VAST-Sim/main/assets/logo/vast_sim_logo_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Nova-chen151/VAST-Sim/main/assets/logo/vast_sim_logo.svg">
  <img src="https://raw.githubusercontent.com/Nova-chen151/VAST-Sim/main/assets/logo/vast_sim_logo.svg" alt="VAST-Sim" width="72%">
</picture>

### *从真实到对抗：面向端到端自动驾驶测试的多样化交通场景生成*

[![论文](https://img.shields.io/badge/Paper-Coming_Soon-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](#)
[![项目主页](https://img.shields.io/badge/Project_Page-VAST--Sim-5F259F?style=for-the-badge&logo=homepage&logoColor=white)](https://nova-chen151.github.io/VAST-Sim/)
[![权重指南](https://img.shields.io/badge/Checkpoints-Guide-ffc107?style=for-the-badge&logo=huggingface&logoColor=white)](https://github.com/Nova-chen151/VAST-Sim/blob/main/checkpoints/README.zh-CN.md)
[![Apache-2.0 许可证](https://img.shields.io/badge/LICENSE-Apache--2.0-019B8F?style=for-the-badge&logo=apache&logoColor=white)](https://github.com/Nova-chen151/VAST-Sim/blob/main/LICENSE)


<img src="https://raw.githubusercontent.com/Nova-chen151/VAST-Sim/main/assets/overview.png" alt="VAST-Sim 框架总览" width="100%" />

</div>


## 🔥 核心亮点

- 🏗️ 面向运动学约束的交互式 Mamba 流匹配模型，用于学习自然交通先验，生成兼具多样性与物理合理性的多智能体联合轨迹。
- 🚀 先验约束的对抗对齐范式，面向端到端自动驾驶测试协同平衡交通真实性、交互多样性与对抗有效性。
- 🔬 基于 [AlpaSim](https://github.com/NVlabs/alpasim) 构建的统一闭环仿真评测管线，支持 NuRec 与 OmniDreams 渲染后端，用于系统评测视觉端到端驾驶策略。

## 📢 最新动态

- **`[2026/11]`** 发布 VAST-Sim 自然交通先验代码库及 AlpaSim 3D 闭环评测（支持 NuRec 与 OmniDreams）。

---

## 📌 目录

- 🎯 [快速开始](#-快速开始)
- 📦 [权重与数据准备](#-权重与数据准备)
  - [1. 准备模型权重](#1-准备模型权重)
  - [2. 准备 WOMD 数据](#2-准备-womd-数据)
- ⚙️ [训练与 EMA 导出](#-训练与-ema-导出)
- 🔍 [推理与评测](#-推理与评测)
  - [轨迹采样](#轨迹采样)
  - [WOSAC 评测](#wosac-评测)
- 🌐 [3D 闭环评测（AlpaSim）](#-3d-闭环评测alpasim)
  - [演示视频](#演示视频)
  - [运行闭环仿真](#运行闭环仿真)
- ❤️ [致谢](#-致谢)
- ⭐ [许可证](#-许可证)

---

## 🎯 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/Nova-chen151/VAST-Sim.git
cd VAST-Sim
```

### 2. 创建运行环境

VAST-Sim 在 **Linux x86_64**、**Python 3.11**、**PyTorch 2.4.1 + CUDA 12.1**、PyG（`torch-scatter`、`torch-cluster`）与 `mamba-ssm==2.2.6.post3` 下验证通过。执行安装前请先加载 CUDA 12.1（含 `nvcc`）及兼容的 C++ 编译器：

```bash
bash scripts/install_environment.sh
source .venv/bin/activate
python scripts/check_environment.py
```

如需自定义虚拟环境路径或安装独立的 Ampere（`sm_80` / A800）CUDA 扩展覆盖层，请参阅 [`docs/install.md`](https://github.com/Nova-chen151/VAST-Sim/blob/main/docs/install.md)。

### 3. 快速结构校验（无需 GPU 与权重）

```bash
python3 run_alpasim.py list
python3 -m unittest discover -s tests -v
```

---

## 📦 权重与数据准备

### 1. 准备模型权重

本仓库不包含大体积模型权重与 Singularity 容器。[`checkpoints/`](https://github.com/Nova-chen151/VAST-Sim/blob/main/checkpoints/README.zh-CN.md) 和 [`runtime/`](https://github.com/Nova-chen151/VAST-Sim/blob/main/runtime/README.zh-CN.md) 下的每个子目录均配有中英文说明文档，详细列出了上游 Hugging Face 仓库、固定 Revision、所需文件名与下载命令。

- **仅运行 WOMD 自然交通仿真**：只需准备 [`checkpoints/vast_sim/womd/best_ema.ckpt`](https://github.com/Nova-chen151/VAST-Sim/blob/main/checkpoints/vast_sim/womd/README.zh-CN.md)（约 17.7 MB）。
- **运行 AlpaSim 3D 闭环评测**：还需按需准备渲染器（`nurec` 或 `omnidreams`）、目标主车模型权重（`checkpoints/ego/`）、共享底座权重（`checkpoints/shared/`）、兼容软链接（`checkpoints/weights/`）以及容器运行环境（`runtime/`）。

```text
VAST-Sim/
├── assets/
│   ├── logo/                           # 浅色与深色模式动态矢量 Logo
│   ├── overview.png                    # 方法框架总览图
│   ├── womd_stats.yaml                 # 动作归一化统计文件（已随仓库附带）
│   ├── scenes/                         # 闭环示例场景准备文件与 BEV 底图（已附带）
│   ├── gifs/                           # 轻量级闭环演示 GIF 预览
│   └── videos/                         # 完整分辨率多视角 + BEV 闭环演示视频
├── checkpoints/                        # 模型权重目录（详见 checkpoints/README.zh-CN.md）
│   ├── vast_sim/womd/                  # VAST-Sim 自然交通先验（best_ema.ckpt）
│   ├── ego/                            # 9 种主车策略权重（Alpamayo、Qwen-Drive、WAM 等）
│   ├── renderers/                      # NuRec USDZ 与 OmniDreams 世界模型权重
│   ├── shared/                         # 共享底座权重（LingBot-VA、Qwen3-VL-8B、Wan2.2 与缓存）
│   └── weights/                        # 兼容路径相对软链接
├── configs/
│   ├── vast.json                       # VAST-Sim 模型与采样配置
│   └── alpasim/                        # 15 个固定的 NuRec / OmniDreams 闭环配置
├── docs/                               # 安装、AlpaSim 闭环及许可证文档
├── integrations/alpasim/               # AlpaSim 适配、Slurm 启动与 BEV/相机视频导出
├── runtime/                            # 容器与离线 Python 运行环境（详见 runtime/README.zh-CN.md）
├── scripts/                            # 环境安装、检查与 Ampere 扩展覆盖层脚本
├── tests/                              # 单元与接口契约测试
├── third_party/                        # 第三方 AlpaSim、OmniDreams、主车适配器及 TrajTok 评测器
│   └── wosac_fast_eval_tool/           # 来自 TrajTok 的 PyTorch WOSAC 2025 评测器
├── vast/                               # VAST-Sim 核心模型、Mamba 层、数据模块与推理运行时
├── preprocess.py                       # 原始 WOMD → 仅含历史的推理缓存
├── train.py                            # 自然交通先验训练入口
├── export_checkpoint.py                # 训练权重 → 展开的 EMA 推理权重
├── infer.py                            # 多智能体联合轨迹采样
├── evaluate.py                         # 本地 WOSAC 2025 真实性评测
└── run_alpasim.py                      # AlpaSim 闭环仿真统一入口
```

校验已放置的 VAST-Sim 权重：

```bash
python scripts/check_environment.py --checkpoint checkpoints/vast_sim/womd/best_ema.ckpt --device cuda:0
```

### 2. 准备 WOMD 数据

请另行下载 [Waymo Open Motion Dataset (WOMD)](https://waymo.com/open/data/motion/)（未压缩 Scenario TFRecord 格式）。

#### 推理缓存（仅包含历史帧与地图）

```bash
python preprocess.py --input /path/to/womd/validation --output data/history
```

支持原始 Scenario `.pb`、TFRecord 分片或输入目录，输出 11 帧历史观测、静态道路边界与动态地图信号。

#### 训练与评测缓存（含独立验证集 GT）

确保 `/path/to/raw_womd` 下包含 `training/` 与 `validation/` 子目录：

```bash
python -m vast.data_preprocess --input_dir /path/to/raw_womd --output_dir data/cache --split training
python -m vast.data_preprocess --input_dir /path/to/raw_womd --output_dir data/cache --split validation
```

执行后将生成 `data/cache/training/`、`data/cache/validation/` 和 `data/cache/validation_gt/`。

---

## ⚙️ 训练与 EMA 导出

### 训练自然交通先验

在 8 卡 GPU 上训练（单卡 batch size 为 `4`，共 32 个 epoch）：

```bash
python train.py --train-cache data/cache/training --val-cache data/cache/validation --gt-dir data/cache/validation_gt --output outputs/train --devices 8 --epochs 32 --batch-size 4 --workers 4 --seed 2027
```

从完整训练检查点（`last.ckpt`）恢复训练：

```bash
python train.py --train-cache data/cache/training --val-cache data/cache/validation --gt-dir data/cache/validation_gt --output outputs/train --devices 8 --epochs 32 --resume outputs/train/checkpoints/last.ckpt
```

### 导出展开的 EMA 推理权重

将完整训练 checkpoint 转换为轻量的纯推理 EMA 权重：

```bash
python export_checkpoint.py --input outputs/train/checkpoints/<best_checkpoint>.ckpt --output checkpoints/vast_sim/womd/best_ema.ckpt
```

---

## 🔍 推理与评测

### 合成场景冒烟测试

生成自包含的合成演示场景并执行推理：

```bash
python examples/make_synthetic.py
python infer.py --input examples/input/synthetic_demo.pkl --output outputs/synthetic --checkpoint checkpoints/vast_sim/womd/best_ema.ckpt --device cuda:0 --seed 2027
```

### 轨迹采样

```bash
python infer.py --input data/history --output outputs/womd --checkpoint checkpoints/vast_sim/womd/best_ema.ckpt --device cuda:0 --seed 2027
```

### WOSAC 评测

评测基于 [`third_party/wosac_fast_eval_tool/`](https://github.com/Nova-chen151/VAST-Sim/blob/main/third_party/wosac_fast_eval_tool/README.zh-CN.md) 中来自 [TrajTok](https://github.com/Thinklab-SJTU/TrajTok) 的 GPU 加速 PyTorch WOSAC 2025 评测工具：

```bash
python evaluate.py --predictions outputs/womd --gt-dir data/cache/validation_gt --output outputs/womd_metrics.json --device cuda:0
```

---

## 🌐 3D 闭环评测（AlpaSim）

在 3D 闭环评测中，**VAST-Sim** 控制周围交通参与者，所选端到端驾驶策略根据 **NuRec** 或 **OmniDreams** 渲染的相机图像控制主车行驶。

### 演示视频

<table>
  <tr>
    <td align="center">
      <img src="https://raw.githubusercontent.com/Nova-chen151/VAST-Sim/main/assets/gifs/nurec_alpamayo-r1.gif" alt="Alpamayo-R1 on NuRec" width="100%" /><br/>
      <b>NuRec × Alpamayo-R1</b>（<a href="https://github.com/Nova-chen151/VAST-Sim/blob/main/assets/videos/NuRec/alpamayo-r1_4views_bev.mp4">完整 MP4</a>）
    </td>
    <td align="center">
      <img src="https://raw.githubusercontent.com/Nova-chen151/VAST-Sim/main/assets/gifs/nurec_alpamayo2.gif" alt="Alpamayo2 on NuRec" width="100%" /><br/>
      <b>NuRec × Alpamayo2</b>（<a href="https://github.com/Nova-chen151/VAST-Sim/blob/main/assets/videos/NuRec/alpamayo2_4views_bev.mp4">完整 MP4</a>）
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="https://raw.githubusercontent.com/Nova-chen151/VAST-Sim/main/assets/gifs/omnidreams_alpamayo-r1.gif" alt="Alpamayo-R1 on OmniDreams" width="100%" /><br/>
      <b>OmniDreams × Alpamayo-R1</b>（<a href="https://github.com/Nova-chen151/VAST-Sim/blob/main/assets/videos/OmniDreams/alpamayo-r1_4views_bev.mp4">完整 MP4</a>）
    </td>
    <td align="center">
      <img src="https://raw.githubusercontent.com/Nova-chen151/VAST-Sim/main/assets/gifs/omnidreams_alpamayo2.gif" alt="Alpamayo2 on OmniDreams" width="100%" /><br/>
      <b>OmniDreams × Alpamayo2</b>（<a href="https://github.com/Nova-chen151/VAST-Sim/blob/main/assets/videos/OmniDreams/alpamayo2_4views_bev.mp4">完整 MP4</a>）
    </td>
  </tr>
</table>

全部主车策略的完整分辨率多视角 + BEV 演示视频位于 [`assets/videos/NuRec/`](https://github.com/Nova-chen151/VAST-Sim/blob/main/assets/videos/NuRec/README.zh-CN.md) 和 [`assets/videos/OmniDreams/`](https://github.com/Nova-chen151/VAST-Sim/blob/main/assets/videos/OmniDreams/README.zh-CN.md)。

### 运行闭环仿真

```bash
python run_alpasim.py list
python run_alpasim.py check --renderer nurec --ego alpamayo-r1 --files-only
python run_alpasim.py check --renderer omnidreams --ego alpamayo-r1 --files-only
python run_alpasim.py run --renderer nurec --ego alpamayo-r1 --out outputs/alpasim/nurec_r1 --smoke --account YOUR_ACCOUNT
python run_alpasim.py run --renderer omnidreams --ego alpamayo-r1 --out outputs/alpasim/omni_r1 --account YOUR_ACCOUNT
python run_alpasim.py export --run outputs/alpasim/omni_r1
```

在已有 Slurm 分配内同步运行可加 `--allocated`，仅生成运行清单不提交作业可加 `--prepare-only`。GPU 分配、渲染器时钟与常见问题详见 [`docs/alpasim.md`](https://github.com/Nova-chen151/VAST-Sim/blob/main/docs/alpasim.md)。

---

## ❤️ 致谢

衷心感谢以下开源项目与模型生态对本工作的支持：

- [SMART](https://github.com/rainmaker22/SMART) | [CAT-K](https://github.com/NVlabs/cat-k) | [TrajTok](https://github.com/Thinklab-SJTU/TrajTok) | [Mamba](https://github.com/state-spaces/mamba) | [Waymo Open Dataset](https://github.com/waymo-research/waymo-open-dataset)
- [AlpaSim](https://github.com/NVlabs/alpasim) | [NVIDIA PhysicalAI-AV NuRec](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec) | [OmniDreams](https://huggingface.co/nvidia/omni-dreams-models)
- [Alpamayo](https://github.com/NVlabs/alpamayo) | [Qwen-Drive](https://github.com/QwenLM/Qwen-Drive-1.0) | [DriveWAM](https://github.com/chenshi3/DriveWAM) | [SimWAM](https://github.com/H-EmbodVis/SimWAM) | [VaVAM](https://github.com/valeoai/VideoActionModel) | [TransFuser](https://huggingface.co/longpollehn/tfv6_navsim)

---

## ⭐ 许可证

本仓库中的 VAST-Sim 原创代码采用 [Apache-2.0 License](https://github.com/Nova-chen151/VAST-Sim/blob/main/LICENSE) 开源。第三方组件、数据集、模型权重及带有文件级许可声明的继承文件继续适用其各自的上游许可条款，详见 [`docs/license_notes.md`](https://github.com/Nova-chen151/VAST-Sim/blob/main/docs/license_notes.md)。
