[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# Runtime Containers & Offline Environments (`runtime/`)

This directory holds Singularity/Apptainer containers and optional offline Python environments required for 3D closed-loop evaluation via `run_alpasim.py`.

For standalone WOMD preprocessing, training, inference, and `fast_2025` evaluation, you do **not** need `runtime/`; install a regular Python 3.11 virtual environment with `bash scripts/install_environment.sh`.

## Directory Overview

| Subdirectory | Purpose | Required For |
|---|---|---|
| [`alpasim/`](alpasim/README.md) | AlpaSim & NuRec Singularity images (`alpasim-base-0.134.0.sif`, `nre-ga-26.04.sif`), root overlay, and runtime cache | All `run_alpasim.py` runs |
| [`omnidreams/`](omnidreams/README.md) | OmniDreams / FlashDreams Singularity image (`flashdreams.sif`) | `--renderer omnidreams` |
| [`vast_python/`](vast_python/README.md) | Python 3.11 environment for the VAST-Sim traffic service inside AlpaSim | All `run_alpasim.py` runs |
| [`ego_deps/`](ego_deps/README.md) | Extra Python dependencies for third-party ego services (`qwen-drive`, `simwam`, `drivewam`, `transfuser`) | External ego policies |
| [`vast_cuda80/`](vast_cuda80/README.md) | Separate `sm_80` (A800/A100) PyG & Mamba CUDA extension overlay | Running on NVIDIA Ampere (`sm_80`) GPUs |

See [`docs/alpasim.md`](../docs/alpasim.md) for detailed closed-loop runtime setup instructions.
