[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# OmniDreams Renderer Checkpoints (`checkpoints/renderers/omnidreams/`)

Required for `--renderer omnidreams` (single-view distilled 720p 30 FPS video world model).

## Models to Download

All three Hugging Face repositories must be placed in an offline Hugging Face hub cache layout under `checkpoints/renderers/omnidreams/hub/` (~20.8 GB total):

| Model | Hugging Face Repo | Pinned Revision | Required Files | Approx. Size |
|---|---|---|---|---:|
| OmniDreams Single-View Distilled | [`nvidia/omni-dreams-models`](https://huggingface.co/nvidia/omni-dreams-models) *(gated)* | `253701787e2f99efec31aaab665d0d9e0cc1eb4a` | `single_view/2b_res720p_30fps_i2v_hdmap_distilled.pt` | 4.12 GB |
| Cosmos-Reason1-7B | [`nvidia/Cosmos-Reason1-7B`](https://huggingface.co/nvidia/Cosmos-Reason1-7B) *(gated)* | `3210bec0495fdc7a8d3dbb8d58da5711eab4b423` | 4 safetensors shards + index, config, tokenizer | 16.59 GB |
| LightX2V Autoencoders | [`lightx2v/Autoencoders`](https://huggingface.co/lightx2v/Autoencoders) | `main` | `lightvaew2_1.pth`, `lighttaew2_1.pth` | 77.5 MB |

## Expected Directory Layout

```text
checkpoints/renderers/omnidreams/
└── hub/
    ├── models--nvidia--omni-dreams-models/
    │   ├── refs/main                                              # contains: 253701787e2f99efec31aaab665d0d9e0cc1eb4a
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
        ├── refs/main                                              # contains: main
        └── snapshots/main/
            ├── lightvaew2_1.pth
            └── lighttaew2_1.pth
```

## Download Commands

```bash
# 1. OmniDreams single-view distilled checkpoint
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

# 3. LightX2V Autoencoders
huggingface-cli download lightx2v/Autoencoders \
  lightvaew2_1.pth lighttaew2_1.pth \
  --local-dir checkpoints/renderers/omnidreams/hub/models--lightx2v--Autoencoders/snapshots/main
mkdir -p checkpoints/renderers/omnidreams/hub/models--lightx2v--Autoencoders/refs
printf 'main' > checkpoints/renderers/omnidreams/hub/models--lightx2v--Autoencoders/refs/main
```

OmniDreams also requires the `flashdreams.sif` container under [`runtime/omnidreams/`](../../../runtime/omnidreams/README.md) and an NVIDIA driver `>= 580`.
