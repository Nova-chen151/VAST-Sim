[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# Shared Foundation Models & Offline Caches (`checkpoints/shared/`)

This directory stores shared VLM / VAE / T5 backbones and offline Hugging Face hub caches required by specific ego driving policies.

| Subdirectory | Model / Purpose | Upstream Source | Approx. Size | Required By |
|---|---|---|---:|---|
| [`LingBot-VA/`](LingBot-VA/README.md) | LingBot-VA Base (VAE + Text Encoder + Tokenizer) | [`robbyant/lingbot-va-base`](https://huggingface.co/robbyant/lingbot-va-base) | 14.2 GB | `drivewam` |
| [`Qwen3-VL-8B/`](Qwen3-VL-8B/README.md) | Qwen3-VL-8B-Instruct | [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | 17.5 GB | `drivewam` |
| [`Wan2.2/`](Wan2.2/README.md) | Wan2.2-TI2V-5B (VAE + UMT5-XXL Encoder & Tokenizer) | [`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | 14.2 GB | `simwam` |
| [`alpasim_hf_cache/`](alpasim_hf_cache/README.md) | Lightweight Qwen3-VL 2B/8B tokenizer & processor cache | `Qwen/Qwen3-VL-{2B,8B}-Instruct` | 23 MB | `alpamayo-r1`, `alpamayo-1.5` |
| [`ego_hf_cache/`](ego_hf_cache/README.md) | Transformers / diffusers cache for extra ego services | Auto-populated / offline mirror | <1 MB | `qwen-drive-*`, `simwam`, `drivewam` |
| [`hub_views/`](hub_views/README.md) | Offline HF hub symlink views (zero duplicate weights) | Local relative symlinks | — | `alpamayo-1.5`, `alpamayo2` |
