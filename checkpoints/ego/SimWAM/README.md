[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# SimWAM Checkpoint (`checkpoints/ego/SimWAM/`)

Required for `--ego simwam` with both `nurec` and `omnidreams` renderers.

## Model to Download

- **Hugging Face**: [`H-EmbodVis/SimWAM`](https://huggingface.co/H-EmbodVis/SimWAM)
- **Pinned Revision**: `5d4492937e357e6ca64de128cdccbd25c2b34f30`
- **Approx. Size**: ~12.04 GB

## Expected Directory Layout

```text
checkpoints/ego/SimWAM/
├── config.json
├── data/
│   └── physicalai_dataset_stats.json
├── weights/
│   └── SimWAM-PAI-AV.pt            # (~12.04 GB)
└── fixed_text_context.pt           # (~2.1 MB, pre-encoded Wan2.2 UMT5-XXL prompt tensor [256, 4096])
```

## Download Command

```bash
huggingface-cli download H-EmbodVis/SimWAM \
  --revision 5d4492937e357e6ca64de128cdccbd25c2b34f30 \
  --include "config.json" "data/physicalai_dataset_stats.json" "weights/SimWAM-PAI-AV.pt" \
  --local-dir checkpoints/ego/SimWAM
```

## Pre-Encoded Text Context (`fixed_text_context.pt`)

SimWAM runs in `action_only` mode using a fixed UMT5-XXL text embedding cached in `checkpoints/ego/SimWAM/fixed_text_context.pt` (shape `[256, 4096]`), encoded with the Wan2.2 T5 encoder (`checkpoints/shared/Wan2.2/`) from SimWAM's default driving prompt (see `third_party/ego_drivers/models/simwam/src/simwam/datasets/navsim/navsim_dataset.py`).

## Additional Dependencies

1. [`checkpoints/shared/Wan2.2/`](../../shared/Wan2.2/README.md) (`Wan-AI/Wan2.2-TI2V-5B` — `Wan2.2_VAE.pth`, `models_t5_umt5-xxl-enc-bf16.pth`, `google/umt5-xxl/`).
2. Compatibility symlinks `checkpoints/weights/simwam -> ../ego/SimWAM` and `checkpoints/weights/wan22 -> ../shared/Wan2.2` (see [`checkpoints/weights/README.md`](../../weights/README.md)).
