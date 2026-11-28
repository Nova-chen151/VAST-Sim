[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# Alpamayo 2 Super & Cosmos-Reason2-8B (`checkpoints/ego/Alpamayo2/`)

Required for `--ego alpamayo2` with both `nurec` and `omnidreams` renderers (`nvidia/Cosmos-Reason2-8B` is also shared by `--ego alpamayo-1.5`).

## Models to Download

1. **Alpamayo 2 Super (34B)**
   - **Hugging Face**: [`nvidia/Alpamayo2-Super`](https://huggingface.co/nvidia/Alpamayo2-Super) *(gated — OpenMDW-1.1 license)*
   - **Approx. Size**: ~71.6 GB (15 safetensors shards + `model.safetensors.index.json` + config & tokenizer files)
2. **Cosmos-Reason2-8B**
   - **Hugging Face**: [`nvidia/Cosmos-Reason2-8B`](https://huggingface.co/nvidia/Cosmos-Reason2-8B) *(gated — NVIDIA Open Model License)*
   - **Pinned Revision**: `a9fae2cf89dc64db96b12860417f0eb403013bb9`
   - **Approx. Size**: ~17.5 GB (4 safetensors shards + `model.safetensors.index.json` + config & tokenizer files)

## Expected Directory Layout

```text
checkpoints/ego/Alpamayo2/
├── models--nvidia--Alpamayo2-Super/
│   ├── config.json
│   ├── model.safetensors.index.json
│   ├── model-00001-of-00015.safetensors
│   ├── ...
│   └── model-00015-of-00015.safetensors
└── models--nvidia--Cosmos-Reason2-8B/
    ├── config.json
    ├── model.safetensors.index.json
    ├── model-00001-of-00004.safetensors
    ├── ...
    └── model-00004-of-00004.safetensors
```

## Download Commands

```bash
huggingface-cli download nvidia/Alpamayo2-Super \
  --local-dir checkpoints/ego/Alpamayo2/models--nvidia--Alpamayo2-Super

huggingface-cli download nvidia/Cosmos-Reason2-8B \
  --revision a9fae2cf89dc64db96b12860417f0eb403013bb9 \
  --local-dir checkpoints/ego/Alpamayo2/models--nvidia--Cosmos-Reason2-8B
```

## Additional Requirements

Set up the offline hub view symlink in [`checkpoints/shared/hub_views/`](../../shared/hub_views/README.md) (`alpamayo2/`) so Transformers resolves `nvidia/Cosmos-Reason2-8B` offline. Default AlpaSim allocation for `alpamayo2` is `2 x A800` GPUs.
