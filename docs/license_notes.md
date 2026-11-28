# License and Provenance Notices

Original VAST-Sim code in this repository is released under the [Apache-2.0 License](../LICENSE). All original file-level copyright headers and upstream license notices for inherited and third-party components are preserved verbatim and remain governed by their respective terms.

## 1. Inherited Files Carrying `LicenseRef-NvidiaProprietary`

The following 15 files inherited from upstream SMART / CAT-K carry `SPDX-License-Identifier: LicenseRef-NvidiaProprietary` headers stating that use, reproduction, disclosure, or distribution requires an express license agreement from NVIDIA Corporation:

- `vast/data_preprocess.py`
- `vast/datamodules/scalable_datamodule.py`
- `vast/datamodules/target_builder.py`
- `vast/datasets/scalable_dataset.py`
- `vast/metrics/__init__.py`
- `vast/metrics/min_ade.py`
- `vast/metrics/wosac_submission.py`
- `vast/modules/map_encoder.py`
- `vast/support/__init__.py`
- `vast/support/pylogger.py`
- `vast/support/wosac_utils.py`
- `vast/utils/__init__.py`
- `vast/utils/geometry.py`
- `vast/utils/preprocess.py`
- `vast/utils/rollout.py`

All original headers have been preserved verbatim. Before public redistribution under an open-source license, obtain appropriate clearance or replace the affected implementations with cleanly licensed alternatives and revalidate.

## 2. Upstream & Third-Party Components

- **SMART Upstream License**: Upstream SMART is released under Apache-2.0 (see root [`LICENSE`](../LICENSE)). It does not override the file-specific restrictions above.
- **AlpaSim Overlays (`third_party/alpasim/`)**: Original Apache-2.0 notices from [NVlabs/alpasim](https://github.com/NVlabs/alpasim) are preserved; `third_party/alpasim/VAST_VENDOR.json` documents local overlays.
- **OmniDreams Overlay (`third_party/omnidreams/`)**: Retains original Apache-2.0 notices and vendor provenance (`VAST_VENDOR.json`).
- **Ego Driver Adapters (`third_party/ego_drivers/`)**: Retains upstream notices and individual model licenses (`Alpamayo`, `DriveWAM`, `Qwen-Drive`, `SimWAM`, `TransFuser`, `VaVAM`). See [`third_party/README.md`](../third_party/README.md).
- **Datasets & Model Weights**: WOMD, NVIDIA PhysicalAI-Autonomous-Vehicles-NuRec, and all third-party checkpoints (listed in [`checkpoints/README.md`](../checkpoints/README.md)) remain subject to their respective upstream licenses and are not redistributed in this repository.
- **Fast WOSAC 2025 Evaluator (`third_party/wosac_fast_eval_tool/`)**: Adapted from the PyTorch fast WOSAC metric tool in [Thinklab-SJTU/TrajTok](https://github.com/Thinklab-SJTU/TrajTok) (implementing the 2024/2025 Waymo Open Sim Agents Challenge metric definitions); subject to its upstream repository license.
- **Bundled Small Assets**: `vast/tokens/map_traj_token5.pkl`, `assets/womd_stats.yaml`, and the example prepared scene under `assets/scenes/` should have their redistribution terms verified by project owners prior to public release.
