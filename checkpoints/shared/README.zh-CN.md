[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# 共享底座模型与离线缓存（`checkpoints/shared/`）

本目录存放部分主车策略所共用的 VLM / VAE / T5 底座权重与离线 Hugging Face 缓存。

| 子目录 | 模型 / 用途 | 上游来源 | 约占空间 | 所需主车 |
|---|---|---|---:|---|
| [`LingBot-VA/`](LingBot-VA/README.zh-CN.md) | LingBot-VA Base（VAE + 文本编码器 + 分词器） | [`robbyant/lingbot-va-base`](https://huggingface.co/robbyant/lingbot-va-base) | 14.2 GB | `drivewam` |
| [`Qwen3-VL-8B/`](Qwen3-VL-8B/README.zh-CN.md) | Qwen3-VL-8B-Instruct | [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | 17.5 GB | `drivewam` |
| [`Wan2.2/`](Wan2.2/README.zh-CN.md) | Wan2.2-TI2V-5B（VAE + UMT5-XXL 编码器与分词器） | [`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | 14.2 GB | `simwam` |
| [`alpasim_hf_cache/`](alpasim_hf_cache/README.zh-CN.md) | 轻量 Qwen3-VL 2B/8B 分词器与处理器缓存 | `Qwen/Qwen3-VL-{2B,8B}-Instruct` | 23 MB | `alpamayo-r1`、`alpamayo-1.5` |
| [`ego_hf_cache/`](ego_hf_cache/README.zh-CN.md) | 外部主车服务的 Transformers / Diffusers 缓存 | 自动生成 / 离线镜像 | <1 MB | `qwen-drive-*`、`simwam`、`drivewam` |
| [`hub_views/`](hub_views/README.zh-CN.md) | 离线 HF Hub 软链接视图（无重复权重） | 本地相对软链接 | — | `alpamayo-1.5`、`alpamayo2` |
