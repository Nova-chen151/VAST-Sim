[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# NuRec Scene USDZ (`checkpoints/renderers/nurec/`)

Required for `--renderer nurec` (and also referenced for scene geometry in `--renderer omnidreams`).

## Asset to Download

- **Hugging Face Dataset**: [`nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec) *(gated — accept the NVIDIA AV Dataset License on Hugging Face first)*
- **Example Scene UUID**: `31e55046-8717-4b57-bd9b-5dd01edf8f97`
- **Approx. Size**: ~1.93 GB (`1,933,638,978` bytes)

## Expected Directory Layout

```text
checkpoints/renderers/nurec/
└── 31e55046-8717-4b57-bd9b-5dd01edf8f97/
    └── 31e55046-8717-4b57-bd9b-5dd01edf8f97.usdz
```

## Download Command

```bash
huggingface-cli download nvidia/PhysicalAI-Autonomous-Vehicles-NuRec \
  --repo-type dataset \
  --include "*31e55046-8717-4b57-bd9b-5dd01edf8f97*" \
  --local-dir /tmp/nurec_download

mkdir -p checkpoints/renderers/nurec/31e55046-8717-4b57-bd9b-5dd01edf8f97
mv /tmp/nurec_download/**/31e55046-8717-4b57-bd9b-5dd01edf8f97.usdz \
   checkpoints/renderers/nurec/31e55046-8717-4b57-bd9b-5dd01edf8f97/
```

The matching prepared scene metadata and BEV map are already included under `assets/scenes/`.
