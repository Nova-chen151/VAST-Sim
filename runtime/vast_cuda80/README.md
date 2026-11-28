[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# Ampere (`sm_80`) CUDA Extension Overlay (`runtime/vast_cuda80/`)

Optional isolated overlay containing `sm_80`-compatible wheels for `torch-scatter==2.1.2`, `torch-cluster==1.6.3`, and `mamba-ssm==2.2.6.post3` (Python 3.11, PyTorch 2.4.1+cu121, C++11 ABI false).

Required when `runtime/vast_python/` was compiled for Ada (`sm_89`, e.g., L40) and you also run VAST-Sim on Ampere (`sm_80`, e.g., A800/A100) GPUs. `integrations/alpasim/tools/prior_python.sh` automatically selects this overlay on `sm_80` devices.

## Installation

See [`docs/install.md`](../../docs/install.md#3-ampere-a800--sm_80-cuda-overlay) and run:

```bash
python scripts/install_ampere_overlay.py --wheels /path/to/downloaded/wheels
```

For hosts with GLIBC `< 2.32`, build `mamba-ssm==2.2.6.post3` locally first with `scripts/build_ampere_mamba.sh` and pass `--mamba-build`.
