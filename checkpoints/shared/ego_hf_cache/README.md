[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# Extra Ego Drivers HF Cache (`checkpoints/shared/ego_hf_cache/`)

This directory serves as `HF_HOME` (via symlink `runtime/ego_deps/hf_cache -> ../../checkpoints/shared/ego_hf_cache`) for external ego driver services (`qwen-drive-sft`, `qwen-drive-rl`, `simwam`, `drivewam`).

No large model weights are stored here. It only caches lightweight Hugging Face metadata (`hub/version_diffusers_cache.txt`) and any dynamically imported `transformers_modules/` files when running in offline mode. It is automatically populated during an online warm-up or when syncing an offline environment.
