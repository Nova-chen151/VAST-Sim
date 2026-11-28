[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# SimWAM 权重（`checkpoints/ego/SimWAM/`）

供 `--ego simwam` 在 `nurec` 和 `omnidreams` 渲染器下使用。

## 需要下载的模型

- **Hugging Face**：[`H-EmbodVis/SimWAM`](https://huggingface.co/H-EmbodVis/SimWAM)
- **固定 Revision**：`5d4492937e357e6ca64de128cdccbd25c2b34f30`
- **约占空间**：约 12.04 GB

## 目标目录结构

```text
checkpoints/ego/SimWAM/
├── config.json
├── data/
│   └── physicalai_dataset_stats.json
├── weights/
│   └── SimWAM-PAI-AV.pt            # （约 12.04 GB）
└── fixed_text_context.pt           # （约 2.1 MB，预编码的 Wan2.2 UMT5-XXL 提示张量 [256, 4096]）
```

## 下载命令

```bash
huggingface-cli download H-EmbodVis/SimWAM \
  --revision 5d4492937e357e6ca64de128cdccbd25c2b34f30 \
  --include "config.json" "data/physicalai_dataset_stats.json" "weights/SimWAM-PAI-AV.pt" \
  --local-dir checkpoints/ego/SimWAM
```

## 预编码文本上下文（`fixed_text_context.pt`）

SimWAM 在 `action_only` 模式下使用预缓存的 UMT5-XXL 文本嵌入 `checkpoints/ego/SimWAM/fixed_text_context.pt`（形状 `[256, 4096]`），由 Wan2.2 的 T5 编码器（`checkpoints/shared/Wan2.2/`）对 SimWAM 默认驾驶提示词编码生成（提示词见 `third_party/ego_drivers/models/simwam/src/simwam/datasets/navsim/navsim_dataset.py`）。

## 附加依赖

1. [`checkpoints/shared/Wan2.2/`](../../shared/Wan2.2/README.zh-CN.md)（`Wan-AI/Wan2.2-TI2V-5B` 的 `Wan2.2_VAE.pth`、`models_t5_umt5-xxl-enc-bf16.pth` 和 `google/umt5-xxl/`）。
2. 在 [`checkpoints/weights/README.zh-CN.md`](../../weights/README.zh-CN.md) 中建立 `simwam -> ../ego/SimWAM` 与 `wan22 -> ../shared/Wan2.2` 兼容软链接。
