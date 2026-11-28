[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# Ampere（`sm_80`）CUDA 扩展覆盖层（`runtime/vast_cuda80/`）

独立的 `sm_80`（A800/A100）CUDA 扩展覆盖层，包含匹配版本的 `torch-scatter==2.1.2`、`torch-cluster==1.6.3` 和 `mamba-ssm==2.2.6.post3`（Python 3.11、PyTorch 2.4.1+cu121、C++11 ABI false）。

当基础环境 `runtime/vast_python/` 为 Ada（`sm_89`，L40）编译且需要在 Ampere（`sm_80`，A800/A100）节点上运行 VAST-Sim 时需要此覆盖层。`integrations/alpasim/tools/prior_python.sh` 会在 `sm_80` GPU 上自动选用本目录。

## 安装方式

详见 [`docs/install.md`](../../docs/install.md#3-ampere-a800--sm_80-cuda-overlay)，在计算节点执行：

```bash
python scripts/install_ampere_overlay.py --wheels /path/to/downloaded/wheels
```

若宿主机 GLIBC 版本低于 `2.32`，请先使用 `scripts/build_ampere_mamba.sh` 本地编译 `mamba-ssm==2.2.6.post3`，再通过 `--mamba-build` 传入编译输出目录。
