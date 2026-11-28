#!/usr/bin/env python3
"""Resolve a one-scene template and seal its configuration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

PACKAGE = Path(__file__).resolve().parents[1]
PLACEHOLDER = re.compile(r"\$\{([A-Z0-9_]+)\}")


def resolve(value, paths):
    if isinstance(value, dict):
        return {key: resolve(item, paths) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve(item, paths) for item in value]
    if isinstance(value, str):
        return PLACEHOLDER.sub(lambda match: paths[match[1]], value)
    return value


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def render(template, output_root, environment, driver_environment=None):
    raw = template.read_text()
    root = output_root.resolve()
    paths = dict(environment, PACKAGE_ROOT=str(PACKAGE))
    if paths.get("DRIFT_A_ROOT") and not paths.get("DRIFT_A_MAP_TOKENS"):
        paths["DRIFT_A_MAP_TOKENS"] = str(
            Path(paths["DRIFT_A_ROOT"]) / "vast/tokens/map_traj_token5.pkl"
        )
    if driver_environment is not None:
        paths["DRIVER_SOURCES"] = str(root / "driver_sources.json")
    path_names = set(PLACEHOLDER.findall(raw)) | {"DRIVER_SOURCES"}
    missing = sorted(name for name in path_names if not paths.get(name))
    if missing:
        raise ValueError("Set " + ", ".join(missing))
    for name in path_names:
        # Preserve the virtual environment launcher, which may be a symlink
        # to the system interpreter.
        paths[name] = str(Path(paths[name]).expanduser().absolute())
    manifest = resolve(json.loads(raw), paths)
    if manifest["protocol"] != "drift_a_traffic":
        raise ValueError("Expected drift_a_traffic protocol")
    task, = manifest["tasks"]
    task["case_dir"] = str(root / "runs" / task["scene_uuid"])
    driver = Path(paths["DRIVER_SOURCES"])
    driver_bytes = driver.read_bytes() if driver_environment is None else None
    root.mkdir(parents=True)
    if driver_environment is not None:
        save(driver, {"records": [{"scene_uuid": task["scene_uuid"], "model": task["ego_model"],
                                  "environment": driver_environment}]})
        driver_bytes = driver.read_bytes()
    manifest.update(result_root=str(root), driver_sources=str(driver),
                    driver_sources_sha256=hashlib.sha256(driver_bytes).hexdigest())
    cfg = root / "config" / manifest["protocol"]
    cfg.mkdir(parents=True)
    for folder in ("runs", "state", "logs"):
        (root / folder).mkdir()
    config = cfg / "windows_and_actors.json"
    save(config, [task])
    config.with_suffix(".sha256").write_text(hashlib.sha256(config.read_bytes()).hexdigest() + "\n")
    save(root / "manifest.json", manifest)
    return root / "manifest.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=PACKAGE / "manifest.template.json")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(render(args.template, args.output_root, os.environ))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
