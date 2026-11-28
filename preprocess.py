#!/usr/bin/env python3
"""Build 11-frame VAST-Sim inference caches with static road edges from raw WOMD."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="raw Scenario protobuf, TFRecord shard, or directory")
    parser.add_argument("--output", type=Path, required=True, help="directory for history-only .pkl caches")
    parser.add_argument("--format", choices=("auto", "scenario", "tfrecord"), default="auto")
    parser.add_argument("--compression", choices=("", "GZIP", "ZLIB"), default="", help="TFRecord compression; default uncompressed")
    parser.add_argument("--limit", type=int, help="maximum total scenes across all input files")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from vast.preprocessing import raw_files, read_scenarios, save_cache, scenario_to_cache
    completed = 0
    for source in raw_files(args.input):
        for scenario in read_scenarios(source, format=args.format, compression=args.compression):
            scene = scenario_to_cache(scenario)
            target = save_cache(scene, args.output, overwrite=args.overwrite)
            completed += 1
            print(json.dumps({"phase": "cached", "scenario_id": scene["scenario_id"],
                              "agents": scene["agent"]["num_nodes"], "history_steps": 11,
                              "road_edges": len(scene["road_edges"]), "output": str(target)}), flush=True)
            if args.limit is not None and completed >= args.limit:
                return 0
    if not completed:
        raise ValueError("input contained no scenarios")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
