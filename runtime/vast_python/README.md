[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# VAST-Sim Traffic Prior Python Environment (`runtime/vast_python/`)

Python 3.11 environment used by the AlpaSim traffic prior worker (`integrations/alpasim/tools/prior_python.sh`).

Create it directly with the provided install script (using CUDA 12.1 + PyTorch 2.4.1 + PyG + Mamba 2.2.6.post3):

```bash
bash scripts/install_environment.sh runtime/vast_python
```

If you run on both Ada (`sm_89`, e.g., L40) and Ampere (`sm_80`, e.g., A800/A100) nodes in the same cluster, keep the base environment untouched and install the separate `sm_80` overlay under [`runtime/vast_cuda80/`](../vast_cuda80/README.md).
