# Not a contribution
# Changes made by NVIDIA CORPORATION & AFFILIATES enabling <CAT-K> or otherwise documented as
# NVIDIA-proprietary are not a contribution and subject to the following terms and conditions:
# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, List, Optional

from torch_geometric.data import Dataset

from vast.support import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


class MultiDataset(Dataset):
    def __init__(
        self,
        raw_dir: str,
        transform: Callable,
        tfrecord_dir: Optional[str] = None,
        gt_scenario_dir: Optional[str] = None,
    ) -> None:
        raw_dir = Path(raw_dir)
        self._raw_paths = [p.as_posix() for p in sorted(raw_dir.glob("*"))]
        self._num_samples = len(self._raw_paths)

        self._tfrecord_dir = Path(tfrecord_dir) if tfrecord_dir is not None else None
        gt_path = Path(gt_scenario_dir) if gt_scenario_dir is not None else None
        self._gt_scenario_dir = gt_path if gt_path is not None and gt_path.is_dir() else None
        if gt_path is not None and self._gt_scenario_dir is None:
            log.warning(
                "Fast WOSAC GT cache {} is unavailable; validation will "
                "extract GT from split TFRecords on demand.".format(gt_path)
            )

        log.info("Length of {} dataset is ".format(raw_dir) + str(self._num_samples))
        super(MultiDataset, self).__init__(
            transform=transform, pre_transform=None, pre_filter=None
        )

    @property
    def raw_paths(self) -> List[str]:
        return self._raw_paths

    def len(self) -> int:
        return self._num_samples

    def get(self, idx: int):
        with open(self.raw_paths[idx], "rb") as handle:
            data = pickle.load(handle)

        if self._tfrecord_dir is not None:
            data["tfrecord_path"] = (
                self._tfrecord_dir / (data["scenario_id"] + ".tfrecords")
            ).as_posix()
        if self._gt_scenario_dir is not None:
            gt_path = self._gt_scenario_dir / f"{data['scenario_id']}.pkl"
            if not gt_path.is_file():
                raise FileNotFoundError(
                    f"fast WOSAC GT cache is missing scenario {data['scenario_id']}: "
                    f"{gt_path}"
                )
            with gt_path.open("rb") as handle:
                data["gt_scenario"] = SimpleNamespace(value=pickle.load(handle))
        return data
