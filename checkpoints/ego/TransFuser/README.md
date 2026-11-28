[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# TransFuser Checkpoint (`checkpoints/ego/TransFuser/`)

Required for `--ego transfuser` with the `nurec` renderer.

## Model to Download

- **Hugging Face**: [`longpollehn/tfv6_navsim`](https://huggingface.co/longpollehn/tfv6_navsim) *(AlpaSim Latent TransFuser v6 / LTFv6)*
- **Approx. Size**: ~249 MB

## Expected Directory Layout

```text
checkpoints/ego/TransFuser/
├── config.json         # (~8 KB)
└── model_0060.pth      # (~249 MB)
```

## Download Command

```bash
huggingface-cli download longpollehn/tfv6_navsim \
  model_0060.pth config.json \
  --local-dir checkpoints/ego/TransFuser
```
