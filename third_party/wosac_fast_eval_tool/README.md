[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# Fast WOSAC Evaluation Tool (`third_party/wosac_fast_eval_tool/`)

GPU-accelerated PyTorch implementation of the Waymo Open Sim Agents Challenge (WOSAC) 2024 and 2025 realism metrics.

## Source & Attribution

- **Upstream Project**: [Thinklab-SJTU/TrajTok](https://github.com/Thinklab-SJTU/TrajTok) (*TrajTok: What makes for a good trajectory tokenizer in behavior generation?*)
- **Metric Protocol Definitions**: Waymo Open Sim Agents Challenge (`challenge_2024_config.textproto` and `challenge_2025_sim_agents_config.textproto` from [waymo-open-dataset](https://github.com/waymo-research/waymo-open-dataset))

## Role in VAST-Sim

This tool replaces the slow CPU/TensorFlow official evaluator during local development and validation, supporting batched GPU scoring for all 32 joint rollouts per scenario:

- `evaluate.py` — standalone local WOSAC 2025 evaluation on generated `.npz` rollouts
- `vast/metrics/fast_wosac_metric.py` — online validation WOSAC metric (`WOSACMetrics`) during training
- `vast/data_preprocess.py` — converts raw WOMD scenarios into cached GT dicts (`extract_gt_scenario`)
- `scripts/diagnostics/road_selection.py` — static road-edge distance and collision utilities for road-filtered trajectory selection

> [!NOTE]
> This is an **unofficial** fast PyTorch re-implementation from TrajTok intended for fast local validation and research iteration, not for official Waymo leaderboard submission. Please respect the upstream license of [Thinklab-SJTU/TrajTok](https://github.com/Thinklab-SJTU/TrajTok) and cite TrajTok if you use this evaluator.
