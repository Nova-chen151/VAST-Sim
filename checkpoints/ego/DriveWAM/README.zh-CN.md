[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# DriveWAM 权重（`checkpoints/ego/DriveWAM/`）

供 `--ego drivewam` 在 `nurec` 和 `omnidreams` 渲染器下使用。

## 需要下载的模型

- **Hugging Face**：[`chenchenshi/DriveWAM`](https://huggingface.co/chenchenshi/DriveWAM) *（PhysicalAI-AV 检查点）*
- **约占空间**：约 12.48 GB（`physicalai/diffusion_pytorch_model.safetensors` + `physicalai/config.json`）

## 目标目录结构

```text
checkpoints/ego/DriveWAM/
├── physicalai/
│   ├── config.json
│   └── diffusion_pytorch_model.safetensors
└── online_checkpoint/
    └── transformer -> ../physicalai    # 相对软链接
```

## 下载与软链接命令

```bash
huggingface-cli download chenchenshi/DriveWAM \
  --include "physicalai/*" \
  --local-dir checkpoints/ego/DriveWAM

mkdir -p checkpoints/ego/DriveWAM/online_checkpoint
ln -s ../physicalai checkpoints/ego/DriveWAM/online_checkpoint/transformer
```

## 附加依赖

DriveWAM 同时需要：
1. [`checkpoints/shared/LingBot-VA/`](../../shared/LingBot-VA/README.zh-CN.md)（`robbyant/lingbot-va-base` 的 VAE、文本编码器与分词器）
2. [`checkpoints/shared/Qwen3-VL-8B/`](../../shared/Qwen3-VL-8B/README.zh-CN.md)（`Qwen/Qwen3-VL-8B-Instruct`）
3. 在 [`checkpoints/weights/`](../../weights/README.zh-CN.md) 建立 `drivewam`、`lingbot_va` 与 `qwen3_vl_8b` 兼容软链接。
