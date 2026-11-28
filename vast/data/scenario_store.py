"""Exact, cached lookup of WOMD Scenario records inside TFRecord shards.

The old evaluator accepted a shard path and silently parsed its first record.
That is incorrect whenever a shard contains multiple scenarios.  This module
keeps the record index explicit and validates the requested scenario ID before
returning a proto.  Caches are process-local; forked workers do not share
TensorFlow iterators or mutable proto objects.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Iterable, Mapping


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tf_records(path: Path):
    import tensorflow as tf
    return tf.data.TFRecordDataset([str(path)], compression_type="")


def _parse_scenario(raw: bytes):
    from waymo_open_dataset.protos import scenario_pb2
    scenario = scenario_pb2.Scenario()
    scenario.ParseFromString(raw)
    if not scenario.scenario_id:
        raise ValueError("TFRecord contains a Scenario without scenario_id")
    return scenario


def build_scenario_index(
    tfrecord_paths: Iterable[str | Path],
    output_path: str | Path,
    *,
    include_serialized: bool = False,
) -> dict:
    """Scan each shard once and write one JSONL row per Scenario record."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for raw_path in sorted(Path(path).resolve() for path in tfrecord_paths):
        count = 0
        shard_hash = file_sha256(raw_path)
        for raw in _tf_records(raw_path):
            raw_bytes = bytes(raw.numpy())
            scenario = _parse_scenario(raw_bytes)
            row = {
                "scenario_id": str(scenario.scenario_id),
                "tfrecord_path": str(raw_path),
                "record_index": count,
                "source_shard_sha256": shard_hash,
            }
            if include_serialized:
                row["serialized_scenario_hex"] = raw_bytes.hex()
            rows.append(row)
            count += 1
    seen: set[str] = set()
    duplicates: list[str] = []
    for row in rows:
        scenario_id = row["scenario_id"]
        if scenario_id in seen:
            duplicates.append(scenario_id)
        seen.add(scenario_id)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return {
        "index_path": str(output),
        "record_count": len(rows),
        "unique_scenario_count": len(seen),
        "duplicate_scenario_ids": sorted(set(duplicates)),
        "shards": sorted({row["tfrecord_path"] for row in rows}),
    }


class ScenarioStore:
    """Process-local LRU Scenario store with exact shard record lookup."""

    def __init__(self, index_path: str | Path | None = None, max_cached_scenarios: int = 64):
        self.max_cached_scenarios = max(1, int(max_cached_scenarios))
        self._lock = threading.RLock()
        self._scenario_cache: OrderedDict[tuple[str, int], object] = OrderedDict()
        self._shard_cache: dict[str, list[bytes]] = {}
        self._index: dict[str, dict] = {}
        if index_path is not None:
            self.load_index(index_path)

    def load_index(self, index_path: str | Path) -> None:
        with self._lock:
            self._index.clear()
            with Path(index_path).open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        scenario_id = str(row["scenario_id"])
                        if scenario_id in self._index:
                            raise ValueError(f"duplicate scenario_id in index: {scenario_id}")
                        self._index[scenario_id] = row

    def _read_shard(self, path: Path) -> list[bytes]:
        key = str(path.resolve())
        if key not in self._shard_cache:
            self._shard_cache[key] = [bytes(raw.numpy()) for raw in _tf_records(path)]
        return self._shard_cache[key]

    def get(
        self,
        scenario_id: str,
        tfrecord_path: str | Path | None = None,
        record_index: int | None = None,
    ):
        """Return the exact Scenario; mismatched ID/path/index raises."""

        scenario_id = str(scenario_id)
        with self._lock:
            indexed = self._index.get(scenario_id)
            if indexed is not None:
                expected_path = str(Path(indexed["tfrecord_path"]).resolve())
                expected_index = int(indexed["record_index"])
                if tfrecord_path is not None and str(Path(tfrecord_path).resolve()) != expected_path:
                    raise ValueError(f"scenario {scenario_id} path mismatch: requested {tfrecord_path}, indexed {expected_path}")
                if record_index is not None and int(record_index) != expected_index:
                    raise ValueError(f"scenario {scenario_id} record index mismatch: requested {record_index}, indexed {expected_index}")
                tfrecord_path, record_index = expected_path, expected_index
            if tfrecord_path is None or record_index is None:
                raise KeyError(f"no exact lookup information for scenario_id={scenario_id}")
            path = Path(tfrecord_path).resolve()
            index = int(record_index)
            key = (str(path), index)
            if key in self._scenario_cache:
                scenario = self._scenario_cache.pop(key)
                self._scenario_cache[key] = scenario
                return scenario
            records = self._read_shard(path)
            if index < 0 or index >= len(records):
                raise IndexError(f"record_index={index} out of range for {path} ({len(records)} records)")
            scenario = _parse_scenario(records[index])
            if str(scenario.scenario_id) != scenario_id:
                raise ValueError(
                    f"scenario ID mismatch at {path}[{index}]: requested {scenario_id}, found {scenario.scenario_id}"
                )
            self._scenario_cache[key] = scenario
            while len(self._scenario_cache) > self.max_cached_scenarios:
                self._scenario_cache.popitem(last=False)
            return scenario

    def get_by_id(self, scenario_id: str):
        return self.get(scenario_id)

    def find_in_shard(self, scenario_id: str, tfrecord_path: str | Path):
        """Find an ID by scanning a specified shard, never by taking record 0."""

        scenario_id = str(scenario_id)
        path = Path(tfrecord_path).resolve()
        with self._lock:
            records = self._read_shard(path)
            for record_index, raw in enumerate(records):
                scenario = _parse_scenario(raw)
                if str(scenario.scenario_id) == scenario_id:
                    self._index[scenario_id] = {
                        "scenario_id": scenario_id,
                        "tfrecord_path": str(path),
                        "record_index": record_index,
                        "source_shard_sha256": file_sha256(path),
                    }
                    return self.get(scenario_id, path, record_index)
        raise KeyError(f"scenario_id={scenario_id} not found in shard {path}")

    def cache_info(self) -> dict[str, int]:
        with self._lock:
            return {"cached_scenarios": len(self._scenario_cache), "cached_shards": len(self._shard_cache), "indexed_scenarios": len(self._index)}
