[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# LingBot-VA Base Weights (`checkpoints/shared/LingBot-VA/`)

Shared VAE, text encoder, and tokenizer required by `--ego drivewam`.

## Model to Download

- **Hugging Face**: [`robbyant/lingbot-va-base`](https://huggingface.co/robbyant/lingbot-va-base) *(Apache-2.0)*
- **Pinned Revision**: `68b7bc1b35da6ddc67ea94c4ceb58d768fbb3f9c`
- **Approx. Size**: ~14.20 GB (`vae/`, `text_encoder/`, `tokenizer/`; the `transformer/` weights are provided by DriveWAM instead)

## Expected Directory Layout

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

## Download Command

```bash
huggingface-cli download robbyant/lingbot-va-base \
  --revision 68b7bc1b35da6ddc67ea94c4ceb58d768fbb3f9c \
  --include "vae/*" "text_encoder/*" "tokenizer/*" \
  --local-dir checkpoints/shared/LingBot-VA
```

Also create the compatibility symlink `checkpoints/weights/lingbot_va -> ../shared/LingBot-VA` (see [`checkpoints/weights/README.md`](../../weights/README.md)).
