[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# DriveWAM Checkpoint (`checkpoints/ego/DriveWAM/`)

Required for `--ego drivewam` with both `nurec` and `omnidreams` renderers.

## Model to Download

- **Hugging Face**: [`chenchenshi/DriveWAM`](https://huggingface.co/chenchenshi/DriveWAM) *(PhysicalAI-AV checkpoint)*
- **Approx. Size**: ~12.48 GB (`physicalai/diffusion_pytorch_model.safetensors` + `physicalai/config.json`)

## Expected Directory Layout

```text
checkpoints/ego/DriveWAM/
├── physicalai/
│   ├── config.json
│   └── diffusion_pytorch_model.safetensors
└── online_checkpoint/
    └── transformer -> ../physicalai    # relative symlink
```

## Download & Symlink Commands

```bash
huggingface-cli download chenchenshi/DriveWAM \
  --include "physicalai/*" \
  --local-dir checkpoints/ego/DriveWAM

mkdir -p checkpoints/ego/DriveWAM/online_checkpoint
ln -s ../physicalai checkpoints/ego/DriveWAM/online_checkpoint/transformer
```

## Additional Dependencies

DriveWAM also requires:
1. [`checkpoints/shared/LingBot-VA/`](../../shared/LingBot-VA/README.md) (`robbyant/lingbot-va-base` — VAE, text encoder, tokenizer)
2. [`checkpoints/shared/Qwen3-VL-8B/`](../../shared/Qwen3-VL-8B/README.md) (`Qwen/Qwen3-VL-8B-Instruct`)
3. Compatibility symlinks in [`checkpoints/weights/`](../../weights/README.md) (`drivewam`, `lingbot_va`, `qwen3_vl_8b`).
