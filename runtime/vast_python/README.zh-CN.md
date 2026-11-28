[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# VAST-Sim 交通先验 Python 运行环境（`runtime/vast_python/`）

供 AlpaSim 闭环中的 VAST-Sim 交通先验进程（`integrations/alpasim/tools/prior_python.sh`）使用的 Python 3.11 环境。

可直接使用仓库自带安装脚本创建（CUDA 12.1 + PyTorch 2.4.1 + PyG + Mamba 2.2.6.post3）：

```bash
bash scripts/install_environment.sh runtime/vast_python
```

若同一集群同时使用 Ada（`sm_89`，如 L40）和 Ampere（`sm_80`，如 A800/A100）GPU，请保持本基础环境不变，并在 [`runtime/vast_cuda80/`](../vast_cuda80/README.zh-CN.md) 单独安装 `sm_80` 覆盖层。
