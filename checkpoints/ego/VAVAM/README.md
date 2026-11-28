[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# VaVAM Checkpoint (`checkpoints/ego/VAVAM/`)

Required for `--ego vavam` with both `nurec` and `omnidreams` renderers.

## Models to Download

- **Upstream Repository**: [`valeoai/VideoActionModel`](https://github.com/valeoai/VideoActionModel/releases) *(VaViM / VaVAM + LlamaGen VQ tokenizer)*
- **Approx. Size**: ~2.04 GB total

## Expected Directory Layout

```text
checkpoints/ego/VAVAM/
├── VAM_width_1024_pretrained_139k.pt       # (~1.75 GB, VaVAM policy checkpoint)
├── VQ_ds16_16384_llamagen_encoder.jit      # (~118 MB, VQ tokenizer encoder)
└── VQ_ds16_16384_llamagen_decoder.jit      # (~170 MB, VQ tokenizer decoder)
```

Download the three files from the official [`valeoai/VideoActionModel` Releases](https://github.com/valeoai/VideoActionModel/releases) (or the AlpaSim driver setup scripts in [`NVlabs/alpasim`](https://github.com/NVlabs/alpasim)) and place them directly inside `checkpoints/ego/VAVAM/`.
