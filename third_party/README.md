[![English](https://img.shields.io/badge/English-2878B5?style=flat-square)](README.md) [![Simplified Chinese](https://img.shields.io/badge/Simplified_Chinese-777777?style=flat-square)](README.zh-CN.md)

# Third-Party Components

This directory contains vendored third-party tools, overlays, and adapters used by VAST-Sim:

- **[`wosac_fast_eval_tool/`](wosac_fast_eval_tool/README.md)**: GPU-accelerated PyTorch WOSAC 2024/2025 evaluator adapted from [Thinklab-SJTU/TrajTok](https://github.com/Thinklab-SJTU/TrajTok), used by `evaluate.py`, `vast/metrics/fast_wosac_metric.py`, `vast/data_preprocess.py`, and `scripts/diagnostics/road_selection.py`.
- **`alpasim/`**: Modified [NVlabs/alpasim](https://github.com/NVlabs/alpasim) (v0.134.0) source overlays, original notices, and Apache-2.0 license text. The base AlpaSim runtime is provided by the Singularity container under `runtime/alpasim/`. Local changes are documented in `alpasim/VAST_VENDOR.json`.
- **`omnidreams/`**: Single-view distilled OmniDreams renderer pipeline overlay (`pipeline.py`) and vendor metadata (`VAST_VENDOR.json`). Requires the FlashDreams container under `runtime/omnidreams/`.
- **`ego_drivers/`**: Native/frozen driver wrappers and model-specific adapters for the 9 evaluated ego policies (`Alpamayo-R1`, `Alpamayo-1.5`, `Alpamayo2`, `Qwen-Drive`, `DriveWAM`, `SimWAM`, `TransFuser`, `VaVAM`). All upstream notices are preserved.

The VAST-Sim traffic prior itself lives in `vast/` and is imported by the AlpaSim adapter via `vast.runtime.load_model`. Legacy `drift_a_traffic` / `DRIFT_A_*` identifiers in adapter scripts are retained solely for integration protocol compatibility.

Refer to [`docs/license_notes.md`](../docs/license_notes.md) and each component's license file for redistribution terms.
