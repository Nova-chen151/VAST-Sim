[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# Alpamayo 1.5 Checkpoint (`checkpoints/ego/Alpamayo-1.5/`)

Required for `--ego alpamayo-1.5` with both `nurec` and `omnidreams` renderers.

## Model to Download

- **Hugging Face**: [`nvidia/Alpamayo-1.5-10B`](https://huggingface.co/nvidia/Alpamayo-1.5-10B) *(gated — accept OpenMDW-1.1 license on Hugging Face first)*
- **Approx. Size**: ~22.2 GB (5 safetensors shards + `model.safetensors.index.json` + `config.json`)

## Expected Directory Layout

```text
checkpoints/ego/Alpamayo-1.5/
└── models--nvidia--Alpamayo-1.5-10B/
    ├── config.json
    ├── model.safetensors.index.json
    ├── model-00001-of-00005.safetensors
    ├── ...
    └── model-00005-of-00005.safetensors
```

## Download Command

```bash
huggingface-cli download nvidia/Alpamayo-1.5-10B \
  --local-dir checkpoints/ego/Alpamayo-1.5/models--nvidia--Alpamayo-1.5-10B
```

## Additional Dependencies

Alpamayo 1.5 loads its VLM/processor config from offline Hugging Face hub views:
1. Download [`nvidia/Cosmos-Reason2-8B`](../Alpamayo2/README.md) into `checkpoints/ego/Alpamayo2/models--nvidia--Cosmos-Reason2-8B/`.
2. Populate [`checkpoints/shared/alpasim_hf_cache/`](../../shared/alpasim_hf_cache/README.md) with Qwen3-VL 2B/8B tokenizer/processor configs.
3. Create the relative symlinks in [`checkpoints/shared/hub_views/`](../../shared/hub_views/README.md) (`alpamayo15/` and `alpamayo2/`).
