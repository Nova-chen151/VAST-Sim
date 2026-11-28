[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# OmniDreams / FlashDreams Container (`runtime/omnidreams/`)

Required for `--renderer omnidreams`.

## Expected Contents

```text
runtime/omnidreams/
└── flashdreams.sif        # FlashDreams Singularity container (~8.0 GB)
```

Place the `flashdreams.sif` Singularity image here (built from the NVIDIA OmniDreams / FlashDreams runtime). OmniDreams requires an NVIDIA host driver `>= 580` and the model checkpoints listed in [`checkpoints/renderers/omnidreams/README.md`](../../checkpoints/renderers/omnidreams/README.md).
