#!/usr/bin/env python3
"""Generate 32 joint VAST-Sim futures from version-2 WOMD scene caches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from vast.contracts import ROOT, input_files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="trusted scene .pkl or a directory of .pkl scenes")
    parser.add_argument("--output", type=Path, required=True, help="directory for one .npz and .json per scene")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--profile", choices=("fast32", "paper32"), default="fast32",
                        help="fast32: 32 direct samples; paper32: 64 candidates road-filtered to 32")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/vast_sim/womd/best_ema.ckpt")
    parser.add_argument("--stats", type=Path, default=ROOT / "assets/womd_stats.yaml")
    parser.add_argument("--map-token", type=Path, default=ROOT / "vast/tokens/map_traj_token5.pkl")
    parser.add_argument("--road-edges-dir", type=Path, help="optional <scenario_id>.pkl files containing static road_edges")
    parser.add_argument("--candidate-batch-size", type=int, default=16)
    parser.add_argument("--max-batch-agents", type=int, default=1024)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, help="override candidate seed base; default matches the scene-based evaluation seed")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    from vast.runtime import execution_device_name, infer_scene, load_model, save_result
    from vast.scene import load_scene
    execution_device_name(args.device)
    files = input_files(args.input, args.limit)
    model, device, model_metadata = load_model(args.checkpoint, args.stats, args.map_token, device=args.device)
    print(json.dumps({"phase": "loaded", **model_metadata}), flush=True)
    for path in files:
        scene = load_scene(path, road_edges_dir=args.road_edges_dir)
        arrays, metadata = infer_scene(model, scene, device=device, profile=args.profile,
                                       seed=args.seed, candidate_batch_size=args.candidate_batch_size,
                                       max_batch_agents=args.max_batch_agents)
        metadata.update(model_metadata)
        destination = save_result(args.output, arrays, metadata, overwrite=args.overwrite)
        print(json.dumps({"phase": "saved", "scenario_id": scene["scenario_id"],
                          "output": str(destination), "generation_seconds": metadata["generation_seconds"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
