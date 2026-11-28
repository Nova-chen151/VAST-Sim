[![英文版](https://img.shields.io/badge/英文版-777777?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/简体中文-2878B5?style=flat-square)](README.zh-CN.md)

# 外部主车策略依赖环境（`runtime/ego_deps/`）

当运行外部主车驾驶策略（`qwen-drive-sft`、`qwen-drive-rl`、`simwam`、`drivewam`、`transfuser`）时，`third_party/alpasim/experiments/drift_a_traffic/start_gt_ego.sh` 会挂载本目录下的 Python 依赖覆盖层：

```text
runtime/ego_deps/
├── python/                                           # 外部主车服务共享 Python 依赖
├── envs/
│   ├── drivewam/                                     # DriveWAM 专用依赖
│   └── simwam/                                       # SimWAM 专用依赖
├── transfuser/                                       # TransFuser 专用依赖
└── hf_cache -> ../../checkpoints/shared/ego_hf_cache # 相对软链接
```

从零构建这些依赖覆盖层时，请参考 `third_party/ego_drivers/models/` 下各上游模型的环境文件（如 `drivewam/environment.yml`、`simwam/pyproject.toml`、`qwen_drive/`）。
