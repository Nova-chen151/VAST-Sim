[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# AlpaSim Offline Tokenizer & Processor Cache (`checkpoints/shared/alpasim_hf_cache/`)

Lightweight Hugging Face cache (~23 MB total, **no model weight shards required**) used by AlpaSim's offline Alpamayo drivers (`alpamayo-r1` and `alpamayo-1.5`) to resolve Qwen3-VL tokenizer and processor configs without network access.

## Models to Download (Config & Tokenizer Files Only)

- [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
- [`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)

## Expected Directory Layout

```text
checkpoints/shared/alpasim_hf_cache/
└── hub/
    ├── models--Qwen--Qwen3-VL-8B-Instruct/
    │   └── snapshots/main/
    │       ├── chat_template.json
    │       ├── config.json
    │       ├── generation_config.json
    │       ├── merges.txt
    │       ├── preprocessor_config.json
    │       ├── tokenizer.json
    │       ├── tokenizer_config.json
    │       ├── video_preprocessor_config.json
    │       └── vocab.json
    └── models--Qwen--Qwen3-VL-2B-Instruct/
        └── snapshots/main/
            ├── chat_template.json
            ├── merges.txt
            ├── preprocessor_config.json
            ├── tokenizer.json
            ├── tokenizer_config.json
            ├── video_preprocessor_config.json
            └── vocab.json
```

## Download Commands

```bash
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct \
  --exclude "*.safetensors" "*.bin" "*.pt" \
  --local-dir checkpoints/shared/alpasim_hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/main

huggingface-cli download Qwen/Qwen3-VL-2B-Instruct \
  --exclude "*.safetensors" "*.bin" "*.pt" \
  --local-dir checkpoints/shared/alpasim_hf_cache/hub/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/main
```

When running offline in AlpaSim, link `runtime/alpasim/hf_cache -> ../../checkpoints/shared/alpasim_hf_cache` (handled automatically if importing via `scripts/import_alpasim_bundle.py`).
