[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# 第三方组件说明

本目录包含 VAST-Sim 所依赖的第三方评测工具、适配覆盖层与主车驱动代码：

- **[`wosac_fast_eval_tool/`](wosac_fast_eval_tool/README.zh-CN.md)**：来源于 [Thinklab-SJTU/TrajTok](https://github.com/Thinklab-SJTU/TrajTok) 的 GPU 加速 PyTorch WOSAC 2024/2025 快速评测工具，供 `evaluate.py`、`vast/metrics/fast_wosac_metric.py`、`vast/data_preprocess.py` 和 `scripts/diagnostics/road_selection.py` 调用。
- **`alpasim/`**：基于 [NVlabs/alpasim](https://github.com/NVlabs/alpasim)（v0.134.0）的源码适配覆盖层，保留原始版权声明与 Apache-2.0 许可文本；基础运行环境由 `runtime/alpasim/` 中的 Singularity 容器提供，本地改动记录见 `alpasim/VAST_VENDOR.json`。
- **`omnidreams/`**：单视角蒸馏版 OmniDreams 渲染管线覆盖文件（`pipeline.py`）与元数据（`VAST_VENDOR.json`），需配合 `runtime/omnidreams/` 中的 FlashDreams 容器使用。
- **`ego_drivers/`**：9 种端到端主车策略（`Alpamayo-R1`、`Alpamayo-1.5`、`Alpamayo2`、`Qwen-Drive`、`DriveWAM`、`SimWAM`、`TransFuser`、`VaVAM`）的驱动封装与模型适配代码，均保留原始上游声明。

VAST-Sim 交通先验模型本体位于 `vast/`，AlpaSim 适配器通过 `vast.runtime.load_model` 直接加载；适配脚本中残留的 `drift_a_traffic` / `DRIFT_A_*` 名称仅作为集成协议标识保留。

具体分发条款与许可说明请参阅 [`docs/license_notes.md`](../docs/license_notes.md) 及各组件自带许可文件。
