[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# VAST-Sim Naturalistic Traffic Prior (`checkpoints/vast_sim/womd/`)

Place the VAST-Sim naturalistic traffic prior EMA checkpoint here:

```text
checkpoints/vast_sim/womd/
└── best_ema.ckpt
```

## Model Details

| Field | Value |
|---|---|
| **Model** | VAST-Sim Naturalistic Traffic Prior (`afm_prf_metric_v1`) |
| **Dataset** | Waymo Open Motion Dataset (WOMD) |
| **Parameters** | 4,375,413 (~4.38M) |
| **Epoch** | 31 |
| **Format** | Materialized EMA inference checkpoint (`ema_materialized`) |
| **File Size** | 17,685,716 bytes (~17.7 MB) |
| **SHA256** | `80d18fc6e18e56a33e1990e2e5c52709c70c13a0e40bc37a6363899e4804a8ad` |

## How to Obtain

### Option 1: Download Pretrained Weight

Download `best_ema.ckpt` from [`Nova-chen151/VAST-Sim` Releases](https://github.com/Nova-chen151/VAST-Sim/releases) and place it at:

```text
checkpoints/vast_sim/womd/best_ema.ckpt
```

### Option 2: Train and Export From Scratch

Train on preprocessed WOMD caches and materialize the EMA weights:

```bash
python train.py --train-cache data/cache/training --val-cache data/cache/validation --gt-dir data/cache/validation_gt --output outputs/train --devices 8 --epochs 32 --batch-size 4 --workers 4 --seed 2027
python export_checkpoint.py --input outputs/train/checkpoints/<best_checkpoint>.ckpt --output checkpoints/vast_sim/womd/best_ema.ckpt
```

> [!NOTE]
> `best_ema.ckpt` already has EMA parameters materialized into `state_dict`. Do **not** apply EMA again or pass it to `train.py --resume` (resuming requires a full training checkpoint).

## Required Bundled Companion Assets

These small assets are already included in the repository and must match the checkpoint:
- `assets/womd_stats.yaml` — kinematic action normalization statistics
- `vast/tokens/map_traj_token5.pkl` — map polyline tokens

## Verification

```bash
sha256sum checkpoints/vast_sim/womd/best_ema.ckpt
python scripts/check_environment.py --checkpoint checkpoints/vast_sim/womd/best_ema.ckpt --device cuda:0
```
