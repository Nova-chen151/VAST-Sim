#!/usr/bin/env python3
"""Ensure expected checkpoint and runtime directories exist (no downloads)."""
from pathlib import Path
import argparse
import json

ASSET_DIRECTORIES = [
    "checkpoints",
    "checkpoints/vast_sim",
    "checkpoints/vast_sim/womd",
    "checkpoints/ego",
    "checkpoints/ego/Alpamayo-R1",
    "checkpoints/ego/Alpamayo-1.5",
    "checkpoints/ego/Alpamayo2",
    "checkpoints/ego/DriveWAM",
    "checkpoints/ego/Qwen-Drive",
    "checkpoints/ego/SimWAM",
    "checkpoints/ego/TransFuser",
    "checkpoints/ego/VAVAM",
    "checkpoints/renderers",
    "checkpoints/renderers/nurec",
    "checkpoints/renderers/omnidreams",
    "checkpoints/shared",
    "checkpoints/shared/LingBot-VA",
    "checkpoints/shared/Qwen3-VL-8B",
    "checkpoints/shared/Wan2.2",
    "checkpoints/shared/alpasim_hf_cache",
    "checkpoints/shared/ego_hf_cache",
    "checkpoints/shared/hub_views",
    "checkpoints/weights",
    "runtime",
    "runtime/alpasim",
    "runtime/ego_deps",
    "runtime/omnidreams",
    "runtime/vast_cuda80",
    "runtime/vast_python",
]


def main():
    source = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=source)
    args = parser.parse_args()
    root = args.root.resolve()
    targets = []
    for relative in ASSET_DIRECTORIES:
        rel_path = Path(relative)
        if rel_path.is_absolute() or ".." in rel_path.parts or rel_path.parts[0] not in {"checkpoints", "runtime"}:
            raise ValueError("Invalid asset directory: " + str(relative))
        target = (root / rel_path).resolve()
        if not target.is_relative_to(root):
            raise ValueError("Asset directory escapes project: " + str(relative))
        if target.exists() and not target.is_dir():
            raise FileExistsError(target)
        targets.append(target)
    for target in targets:
        target.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"asset_directories": len(targets), "root": str(root), "downloads": 0}))


if __name__ == "__main__":
    main()
