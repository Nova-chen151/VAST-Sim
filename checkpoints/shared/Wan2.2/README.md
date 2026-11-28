[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# Wan2.2-TI2V-5B VAE & Text Encoder (`checkpoints/shared/Wan2.2/`)

Shared video VAE and UMT5-XXL text encoder/tokenizer required by `--ego simwam`.

## Model to Download

- **Hugging Face**: [`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) *(Apache-2.0)*
- **Pinned Revision**: `921dbaf3f1674a56f47e83fb80a34bac8a8f203e`
- **Approx. Size**: ~14.20 GB (`Wan2.2_VAE.pth` + `models_t5_umt5-xxl-enc-bf16.pth` + `google/umt5-xxl/`)

## Expected Directory Layout

```text
checkpoints/shared/Wan2.2/
├── Wan2.2_VAE.pth                        # (~2.82 GB)
├── models_t5_umt5-xxl-enc-bf16.pth       # (~11.36 GB)
└── google/
    └── umt5-xxl/
        ├── special_tokens_map.json
        ├── spiece.model
        ├── tokenizer.json
        └── tokenizer_config.json
```

## Download Command

```bash
huggingface-cli download Wan-AI/Wan2.2-TI2V-5B \
  --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
  --include "Wan2.2_VAE.pth" "models_t5_umt5-xxl-enc-bf16.pth" "google/umt5-xxl/*" \
  --local-dir checkpoints/shared/Wan2.2
```

Also create the compatibility symlink `checkpoints/weights/wan22 -> ../shared/Wan2.2` (see [`checkpoints/weights/README.md`](../../weights/README.md)).
