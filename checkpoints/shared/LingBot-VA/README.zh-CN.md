[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# LingBot-VA Base 权重（`checkpoints/shared/LingBot-VA/`）

供 `--ego drivewam` 使用的共享 VAE、文本编码器与分词器。

## 需要下载的模型

- **Hugging Face**：[`robbyant/lingbot-va-base`](https://huggingface.co/robbyant/lingbot-va-base) *（Apache-2.0）*
- **固定 Revision**：`68b7bc1b35da6ddc67ea94c4ceb58d768fbb3f9c`
- **约占空间**：约 14.20 GB（仅需 `vae/`、`text_encoder/`、`tokenizer/`；`transformer/` 权重由 DriveWAM 自身提供）

## 目标目录结构

```text
checkpoints/shared/LingBot-VA/
├── text_encoder/
│   ├── config.json
│   ├── model.safetensors.index.json
│   └── model-0000{1..3}-of-00003.safetensors
├── tokenizer/
│   ├── spiece.model
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── special_tokens_map.json
└── vae/
    ├── config.json
    └── diffusion_pytorch_model.safetensors
```

## 下载命令

```bash
huggingface-cli download robbyant/lingbot-va-base \
  --revision 68b7bc1b35da6ddc67ea94c4ceb58d768fbb3f9c \
  --include "vae/*" "text_encoder/*" "tokenizer/*" \
  --local-dir checkpoints/shared/LingBot-VA
```

同时请按 [`checkpoints/weights/README.zh-CN.md`](../../weights/README.zh-CN.md) 创建兼容软链接 `checkpoints/weights/lingbot_va -> ../shared/LingBot-VA`。
