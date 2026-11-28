[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# Alpamayo-R1 (Alpamayo 1) Checkpoint (`checkpoints/ego/Alpamayo-R1/`)

Required for `--ego alpamayo-r1` with both `nurec` and `omnidreams` renderers.

## Model to Download

- **Hugging Face**: [`nvidia/Alpamayo-R1-10B`](https://huggingface.co/nvidia/Alpamayo-R1-10B) *(gated — accept OpenMDW-1.1 license on Hugging Face first)*
- **Approx. Size**: ~22.2 GB (5 safetensors shards + `model.safetensors.index.json` + `config.json`)

## Expected Directory Layout

```text
checkpoints/ego/Alpamayo-R1/
└── alpamayo1/
    └── Alpamayo-R1-10B/
        ├── config.json
        ├── model.safetensors.index.json
        ├── model-00001-of-00005.safetensors
        ├── ...
        └── model-00005-of-00005.safetensors
```

## Download Command

```bash
huggingface-cli download nvidia/Alpamayo-R1-10B \
  --local-dir checkpoints/ego/Alpamayo-R1/alpamayo1/Alpamayo-R1-10B
```

## Additional Requirements

- Offline tokenizer/processor cache under [`checkpoints/shared/alpasim_hf_cache/`](../../shared/alpasim_hf_cache/README.md).
- When running inside the AlpaSim container, `checkpoints/ego/Alpamayo-R1/` is mounted as `/mnt/drivers`. Empty `transfuser/` and `vavam/` mount-point subdirectories may be created automatically at runtime; TransFuser and VAVAM weights themselves reside in `checkpoints/ego/TransFuser/` and `checkpoints/ego/VAVAM/`.
