[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# VAST-Sim AlpaSim 闭环集成

本目录包含供根目录入口 `run_alpasim.py` 调用的 AlpaSim v0.134.0 交通先验适配层、Slurm 启动器（`tools/vast.py`）、运行清单模板以及 BEV / 相机视频导出工具。

完整环境配置、权重下载、默认 GPU 分配和常见问题请参见：
- [`docs/alpasim.md`](../../docs/alpasim.md) — AlpaSim 闭环评测完整指南
- [`docs/install.md`](../../docs/install.md) — 运行环境与 Ampere（`sm_80`）CUDA 扩展覆盖层安装
- [`checkpoints/README.zh-CN.md`](../../checkpoints/README.zh-CN.md) — 所需模型权重与软链接目录说明
- [`runtime/README.zh-CN.md`](../../runtime/README.zh-CN.md) — 所需 Singularity 容器与 Python 环境说明

## 常用命令速查

```bash
# 请在仓库根目录执行
python run_alpasim.py list
python run_alpasim.py check --renderer nurec --ego alpamayo-r1 --files-only
python run_alpasim.py check --renderer omnidreams --ego alpamayo-r1 --files-only

python run_alpasim.py run --renderer nurec --ego alpamayo-r1 \
  --out outputs/alpasim/nurec_r1 --smoke --account YOUR_ACCOUNT

python run_alpasim.py run --renderer omnidreams --ego alpamayo-r1 \
  --out outputs/alpasim/omni_r1 --smoke --account YOUR_ACCOUNT

python run_alpasim.py export --run outputs/alpasim/nurec_r1
```

## 可选：导入已有离线资产包

若已有兼容的离线 AlpaSim 资产包，可一次性导入并校验：

```bash
python scripts/import_alpasim_bundle.py --source /path/to/offline_bundle --mode copy
python scripts/verify_drivewam_bundle.py
```

仅在同一共享文件系统且源权重保持只读不可变时可使用 `--mode hardlink`。
