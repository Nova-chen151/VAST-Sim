[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# AlpaSim 离线分词器与处理器缓存（`checkpoints/shared/alpasim_hf_cache/`）

轻量级 Hugging Face 缓存（总计约 23 MB，**无需下载大权重分片**），供 AlpaSim 离线模式下的 Alpamayo 驱动（`alpamayo-r1`、`alpamayo-1.5`）解析 Qwen3-VL 分词器与处理器配置。

## 需要下载的文件（仅配置与分词器）

- [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
- [`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)

## 目标目录结构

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

## 下载命令

```bash
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct \
  --exclude "*.safetensors" "*.bin" "*.pt" \
  --local-dir checkpoints/shared/alpasim_hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/main

huggingface-cli download Qwen/Qwen3-VL-2B-Instruct \
  --exclude "*.safetensors" "*.bin" "*.pt" \
  --local-dir checkpoints/shared/alpasim_hf_cache/hub/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/main
```

离线运行 AlpaSim 时，需建立软链接 `runtime/alpasim/hf_cache -> ../../checkpoints/shared/alpasim_hf_cache`（使用 `scripts/import_alpasim_bundle.py` 导入时会自动创建）。
