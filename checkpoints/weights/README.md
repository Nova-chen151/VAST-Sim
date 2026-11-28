[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# Compatibility Weight Symlinks (`checkpoints/weights/`)

External ego policy configs (`configs/alpasim/*/*/external-service.yaml`) resolve model directories via `${EXTRA_EGO_ASSETS}/weights/<name>` (where `EXTRA_EGO_ASSETS` points to `checkpoints/`).

Do **not** download duplicate model copies here. Instead, create the following relative symlinks after downloading the models under `checkpoints/ego/` and `checkpoints/shared/`:

```bash
# Run from the repository root
ln -s ../ego/DriveWAM       checkpoints/weights/drivewam
ln -s ../ego/Qwen-Drive     checkpoints/weights/qwen_drive
ln -s ../ego/SimWAM         checkpoints/weights/simwam
ln -s ../shared/LingBot-VA  checkpoints/weights/lingbot_va
ln -s ../shared/Qwen3-VL-8B checkpoints/weights/qwen3_vl_8b
ln -s ../shared/Wan2.2      checkpoints/weights/wan22
```

| Symlink | Target | Used By |
|---|---|---|
| `drivewam` | `../ego/DriveWAM` | `--ego drivewam` |
| `lingbot_va` | `../shared/LingBot-VA` | `--ego drivewam` |
| `qwen3_vl_8b` | `../shared/Qwen3-VL-8B` | `--ego drivewam` |
| `qwen_drive` | `../ego/Qwen-Drive` | `--ego qwen-drive-sft`, `--ego qwen-drive-rl` |
| `simwam` | `../ego/SimWAM` | `--ego simwam` |
| `wan22` | `../shared/Wan2.2` | `--ego simwam` |
