[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# 外部主车服务 HF 缓存（`checkpoints/shared/ego_hf_cache/`）

本目录通过软链接 `runtime/ego_deps/hf_cache -> ../../checkpoints/shared/ego_hf_cache` 作为外部主车驱动服务（`qwen-drive-sft`、`qwen-drive-rl`、`simwam`、`drivewam`）的 `HF_HOME`。

此处不存放大体积模型权重，仅保存轻量的 Hugging Face 缓存元数据（`hub/version_diffusers_cache.txt`）及离线运行所需的动态模块缓存（`modules/transformers_modules/`）。首次联网预热或同步离线环境时会自动填充。
