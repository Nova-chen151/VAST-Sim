[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# VAST-Sim 自然交通先验权重（`checkpoints/vast_sim/womd/`）

请将 VAST-Sim 自然交通先验的已展开 EMA 推理权重放置在本目录：

```text
checkpoints/vast_sim/womd/
└── best_ema.ckpt
```

## 模型信息

| 字段 | 说明 |
|---|---|
| **模型** | VAST-Sim 自然交通先验（`afm_prf_metric_v1`） |
| **训练集** | Waymo Open Motion Dataset（WOMD） |
| **参数量** | 4,375,413（约 4.38M） |
| **轮次** | Epoch 31 |
| **权重格式** | 已展开 EMA 推理权重（`ema_materialized`） |
| **文件大小** | 17,685,716 字节（约 17.7 MB） |
| **SHA256** | `80d18fc6e18e56a33e1990e2e5c52709c70c13a0e40bc37a6363899e4804a8ad` |

## 获取方式

### 方式一：下载预训练权重

从 [`Nova-chen151/VAST-Sim` Releases](https://github.com/Nova-chen151/VAST-Sim/releases) 下载 `best_ema.ckpt` 并保存至：

```text
checkpoints/vast_sim/womd/best_ema.ckpt
```

### 方式二：从头训练并导出

在预处理后的 WOMD 缓存上训练并导出已展开的 EMA 权重：

```bash
python train.py --train-cache data/cache/training --val-cache data/cache/validation --gt-dir data/cache/validation_gt --output outputs/train --devices 8 --epochs 32 --batch-size 4 --workers 4 --seed 2027
python export_checkpoint.py --input outputs/train/checkpoints/<best_checkpoint>.ckpt --output checkpoints/vast_sim/womd/best_ema.ckpt
```

> [!NOTE]
> `best_ema.ckpt` 已将训练期 EMA 参数写入 `state_dict`，请勿再次对其应用 EMA，也不能传给 `train.py --resume`（恢复训练需使用完整训练检查点）。

## 配套小型资产（已随仓库附带）

- `assets/womd_stats.yaml`：运动学动作归一化统计
- `vast/tokens/map_traj_token5.pkl`：地图折线 token 词表

## 校验命令

```bash
sha256sum checkpoints/vast_sim/womd/best_ema.ckpt
python scripts/check_environment.py --checkpoint checkpoints/vast_sim/womd/best_ema.ckpt --device cuda:0
```
