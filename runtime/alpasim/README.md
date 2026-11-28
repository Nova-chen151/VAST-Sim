[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# AlpaSim & NuRec Containers (`runtime/alpasim/`)

Required for all AlpaSim closed-loop runs (`run_alpasim.py`).

## Expected Contents

```text
runtime/alpasim/
├── containers/
│   ├── alpasim-base-0.134.0.sif            # AlpaSim v0.134.0 base runtime (~11.4 GB)
│   └── nre-ga-26.04.sif                    # NVIDIA NuRec sensorsim image (~12.1 GB, for --renderer nurec)
├── cache/
│   ├── alpasim-base-root-overlay.img       # Container overlay image
│   └── python-overrides/casadi-3.7.2/      # Native CasADi override for controller
├── uv/                                     # Offline uv runtime cache
├── alpasim-source/
│   └── data/drivers -> ../../../checkpoints/ego/Alpamayo-R1
└── hf_cache -> ../../checkpoints/shared/alpasim_hf_cache
```

Build or pull the AlpaSim and NuRec container images following the upstream [NVlabs/alpasim](https://github.com/NVlabs/alpasim) (v0.134.0) instructions and convert them to Singularity `.sif` format.
