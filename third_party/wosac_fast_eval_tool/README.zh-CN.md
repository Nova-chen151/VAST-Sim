[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# WOSAC 快速评测工具（`third_party/wosac_fast_eval_tool/`）

基于 PyTorch / GPU 加速实现的 Waymo Open Sim Agents Challenge（WOSAC）2024 与 2025 真实性指标评测工具。

## 来源与致谢

- **上游项目**：[Thinklab-SJTU/TrajTok](https://github.com/Thinklab-SJTU/TrajTok)（*TrajTok: What makes for a good trajectory tokenizer in behavior generation?*）
- **指标协议配置**：Waymo Open Sim Agents Challenge（`challenge_2024_config.textproto` 与 `challenge_2025_sim_agents_config.textproto`，来源于 [waymo-open-dataset](https://github.com/waymo-research/waymo-open-dataset)）

## 在 VAST-Sim 中的用途

该工具用于在本地研发与验证阶段替代速度较慢的官方 CPU/TensorFlow 评测脚本，支持在 GPU 上对单场景 32 条联合 rollout 进行批量加速评测：

- `evaluate.py`：对生成的 `.npz` 预测轨迹执行离线本地 WOSAC 2025 评分
- `vast/metrics/fast_wosac_metric.py`：训练过程中的在线验证集 WOSAC 指标计算（`WOSACMetrics`）
- `vast/data_preprocess.py`：将原始 WOMD 场景转换为独立评测 GT 缓存（`extract_gt_scenario`）
- `scripts/diagnostics/road_selection.py`：用于道路边界过滤采样时的静态道路距离与碰撞特征计算

> [!NOTE]
> 本工具是来自 TrajTok 项目的**非官方** PyTorch 快速重实现，仅用于本地快速验证与研究迭代，不等同于 Waymo 官方排行榜提交结果。使用或再分发请遵守 [Thinklab-SJTU/TrajTok](https://github.com/Thinklab-SJTU/TrajTok) 的上游许可条款并引用 TrajTok。
