[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# Extra Ego Driver Dependencies (`runtime/ego_deps/`)

Python dependency overlays mounted by `third_party/alpasim/experiments/drift_a_traffic/start_gt_ego.sh` when running external ego driving policies (`qwen-drive-sft`, `qwen-drive-rl`, `simwam`, `drivewam`, `transfuser`):

```text
runtime/ego_deps/
├── python/                                           # Shared extra ego service dependencies
├── envs/
│   ├── drivewam/                                     # DriveWAM-specific packages
│   └── simwam/                                       # SimWAM-specific packages
├── transfuser/                                       # TransFuser-specific packages
└── hf_cache -> ../../checkpoints/shared/ego_hf_cache # Relative symlink
```

Refer to each upstream model's requirements under `third_party/ego_drivers/models/` (`drivewam/environment.yml`, `simwam/pyproject.toml`, `qwen_drive/`) when building these overlays from scratch.
