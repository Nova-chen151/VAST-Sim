"""Convert raw WOMD Scenario records to history-only inference caches."""
from __future__ import annotations

from pathlib import Path
import pickle

from .scene import history_scene


def scenario_to_cache(scenario):
    """Reuse the training map/track transforms after removing future records."""
    import pandas as pd
    import torch
    from vast.data_preprocess import (decode_tracks_from_proto, get_agent_features,
                                     decode_map_features_from_proto, get_map_features,
                                     decode_dynamic_map_states_from_proto, process_dynamic_map)
    from vast.utils.preprocess import preprocess_map
    if scenario.current_time_index != 10:
        raise ValueError("this model requires Scenario.current_time_index == 10 (11 historical frames)")
    observed = type(scenario)()
    observed.CopyFrom(scenario)
    observed.ClearField("tracks_to_predict")
    observed.ClearField("objects_of_interest")
    for track in observed.tracks:
        if len(track.states) < 11:
            raise ValueError(f"track {track.id} has fewer than 11 historical states")
        del track.states[11:]
    del observed.dynamic_map_states[11:]
    del observed.timestamps_seconds[11:]
    tracks = decode_tracks_from_proto(observed)
    agents = get_agent_features(tracks, split="testing", num_historical_steps=11, num_steps=11)
    maps = decode_map_features_from_proto(observed.map_features)
    if len(observed.dynamic_map_states):
        lights = process_dynamic_map(decode_dynamic_map_states_from_proto(observed.dynamic_map_states))
        current_lights = lights.loc[lights["time_step"] == 10]
    else:
        current_lights = pd.DataFrame(columns=["lane_id", "time_step", "state"])
    scene = preprocess_map(get_map_features(maps, current_lights))
    road_edges = []
    for feature in observed.map_features:
        if feature.HasField("road_edge"):
            line = torch.tensor([[point.x, point.y, point.z] for point in feature.road_edge.polyline],
                                dtype=torch.float32)
            if line.ndim == 2 and line.shape[0] >= 2:
                road_edges.append(line)
    scene.update(scenario_id=observed.scenario_id, afm_cache_version=2,
                 agent=agents, road_edges=road_edges)
    return history_scene(scene)


def raw_files(path):
    path = Path(path).expanduser().resolve()
    if path.is_file():
        return [path]
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and not p.name.startswith("."))
        if files:
            return files
    raise ValueError("raw input must be a Scenario file, TFRecord shard, or nonempty directory")


def read_scenarios(path, *, format="auto", compression=""):
    from waymo_open_dataset.protos import scenario_pb2
    path = Path(path)
    selected = format
    if selected == "auto":
        selected = "tfrecord" if "tfrecord" in path.name.lower() else "scenario"
    if selected == "scenario":
        scenario = scenario_pb2.Scenario()
        if path.suffix.lower() in {".pbtxt", ".textproto"}:
            from google.protobuf import text_format
            text_format.Parse(path.read_text(encoding="utf-8"), scenario)
        else:
            scenario.ParseFromString(path.read_bytes())
        yield scenario
    elif selected == "tfrecord":
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
        for value in tf.data.TFRecordDataset(str(path), compression_type=compression):
            scenario = scenario_pb2.Scenario()
            scenario.ParseFromString(bytes(value.numpy()))
            yield scenario
    else:
        raise ValueError("format must be auto, scenario, or tfrecord")


def save_cache(scene, folder, *, overwrite=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{scene['scenario_id']}.pkl"
    if target.exists() and not overwrite:
        raise FileExistsError(f"cache exists: {target}; use --overwrite to replace it")
    temporary = target.with_suffix(".pkl.tmp")
    with temporary.open("wb") as handle:
        pickle.dump(scene, handle, protocol=4)
    temporary.replace(target)
    return target
