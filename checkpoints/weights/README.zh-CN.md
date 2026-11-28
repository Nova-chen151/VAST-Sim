[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# 兼容路径软链接（`checkpoints/weights/`）

外部主车策略配置（`configs/alpasim/*/*/external-service.yaml`）通过 `${EXTRA_EGO_ASSETS}/weights/<name>`（其中 `EXTRA_EGO_ASSETS` 指向 `checkpoints/`）索引模型路径。

**请勿在此重复下载模型权重**。在 `checkpoints/ego/` 和 `checkpoints/shared/` 下载完毕后，直接从仓库根目录创建以下 6 个相对软链接：

```bash
# 在仓库根目录执行
ln -s ../ego/DriveWAM       checkpoints/weights/drivewam
ln -s ../ego/Qwen-Drive     checkpoints/weights/qwen_drive
ln -s ../ego/SimWAM         checkpoints/weights/simwam
ln -s ../shared/LingBot-VA  checkpoints/weights/lingbot_va
ln -s ../shared/Qwen3-VL-8B checkpoints/weights/qwen3_vl_8b
ln -s ../shared/Wan2.2      checkpoints/weights/wan22
```

| 软链接名称 | 指向目标 | 对应主车策略 |
|---|---|---|
| `drivewam` | `../ego/DriveWAM` | `--ego drivewam` |
| `lingbot_va` | `../shared/LingBot-VA` | `--ego drivewam` |
| `qwen3_vl_8b` | `../shared/Qwen3-VL-8B` | `--ego drivewam` |
| `qwen_drive` | `../ego/Qwen-Drive` | `--ego qwen-drive-sft`、`--ego qwen-drive-rl` |
| `simwam` | `../ego/SimWAM` | `--ego simwam` |
| `wan22` | `../shared/Wan2.2` | `--ego simwam` |
