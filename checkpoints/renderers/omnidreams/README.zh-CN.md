[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# OmniDreams 渲染器权重（`checkpoints/renderers/omnidreams/`）

供 `--renderer omnidreams`（单视角 720p 30 FPS 蒸馏视频世界模型）使用。

## 需要下载的模型

以下 3 个 Hugging Face 仓库需按离线 HF hub 缓存格式放入 `checkpoints/renderers/omnidreams/hub/`（总计约 20.8 GB）：

| 模型 | Hugging Face 仓库 | 固定 Revision | 所需文件 | 约占空间 |
|---|---|---|---|---:|
| OmniDreams 单视角蒸馏版 | [`nvidia/omni-dreams-models`](https://huggingface.co/nvidia/omni-dreams-models) *（受限）* | `253701787e2f99efec31aaab665d0d9e0cc1eb4a` | `single_view/2b_res720p_30fps_i2v_hdmap_distilled.pt` | 4.12 GB |
| Cosmos-Reason1-7B | [`nvidia/Cosmos-Reason1-7B`](https://huggingface.co/nvidia/Cosmos-Reason1-7B) *（受限）* | `3210bec0495fdc7a8d3dbb8d58da5711eab4b423` | 4 个 safetensors 分片 + index、配置、分词器 | 16.59 GB |
| LightX2V 自动编码器 | [`lightx2v/Autoencoders`](https://huggingface.co/lightx2v/Autoencoders) | `main` | `lightvaew2_1.pth`、`lighttaew2_1.pth` | 77.5 MB |

## 目标目录结构

```text
checkpoints/renderers/omnidreams/
└── hub/
    ├── models--nvidia--omni-dreams-models/
    │   ├── refs/main                                              # 内容：253701787e2f99efec31aaab665d0d9e0cc1eb4a
    │   └── snapshots/253701787e2f99efec31aaab665d0d9e0cc1eb4a/
    │       └── single_view/2b_res720p_30fps_i2v_hdmap_distilled.pt
    ├── models--nvidia--Cosmos-Reason1-7B/
    │   └── snapshots/3210bec0495fdc7a8d3dbb8d58da5711eab4b423/
    │       ├── config.json
    │       ├── model.safetensors.index.json
    │       ├── model-00001-of-00004.safetensors
    │       ├── ...
    │       └── model-00004-of-00004.safetensors
    └── models--lightx2v--Autoencoders/
        ├── refs/main                                              # 内容：main
        └── snapshots/main/
            ├── lightvaew2_1.pth
            └── lighttaew2_1.pth
```

## 下载命令

```bash
# 1. OmniDreams 单视角蒸馏权重
huggingface-cli download nvidia/omni-dreams-models \
  --revision 253701787e2f99efec31aaab665d0d9e0cc1eb4a \
  single_view/2b_res720p_30fps_i2v_hdmap_distilled.pt \
  --local-dir checkpoints/renderers/omnidreams/hub/models--nvidia--omni-dreams-models/snapshots/253701787e2f99efec31aaab665d0d9e0cc1eb4a
mkdir -p checkpoints/renderers/omnidreams/hub/models--nvidia--omni-dreams-models/refs
printf '253701787e2f99efec31aaab665d0d9e0cc1eb4a' > checkpoints/renderers/omnidreams/hub/models--nvidia--omni-dreams-models/refs/main

# 2. Cosmos-Reason1-7B
huggingface-cli download nvidia/Cosmos-Reason1-7B \
  --revision 3210bec0495fdc7a8d3dbb8d58da5711eab4b423 \
  --local-dir checkpoints/renderers/omnidreams/hub/models--nvidia--Cosmos-Reason1-7B/snapshots/3210bec0495fdc7a8d3dbb8d58da5711eab4b423

# 3. LightX2V 自动编码器
huggingface-cli download lightx2v/Autoencoders \
  lightvaew2_1.pth lighttaew2_1.pth \
  --local-dir checkpoints/renderers/omnidreams/hub/models--lightx2v--Autoencoders/snapshots/main
mkdir -p checkpoints/renderers/omnidreams/hub/models--lightx2v--Autoencoders/refs
printf 'main' > checkpoints/renderers/omnidreams/hub/models--lightx2v--Autoencoders/refs/main
```

OmniDreams 另需 [`runtime/omnidreams/`](../../../runtime/omnidreams/README.zh-CN.md) 下的 `flashdreams.sif` 容器以及版本 `>= 580` 的 NVIDIA 驱动。
