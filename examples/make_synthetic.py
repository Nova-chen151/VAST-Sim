"""Create a small, public synthetic scene; no WOMD data are redistributed."""
import pickle
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    output = ROOT / 'examples' / 'input'
    output.mkdir(parents=True, exist_ok=True)
    # Three vehicles, one pedestrian, one cyclist, all with 11 observed frames.
    n, steps = 5, 11
    position = torch.zeros(n, steps, 3)
    velocity = torch.zeros(n, steps, 2)
    heading = torch.zeros(n, steps)
    origins = torch.tensor([[-15., 0.], [10., 3.5], [30., 0.], [5., 8.], [-5., -3.5]])
    speeds = torch.tensor([5., 6., 4., 1., 3.])
    for t in range(steps):
        position[:, t, :2] = origins
        position[:, t, 0] += speeds * (t - 10) * .1
        velocity[:, t, 0] = speeds
    shape = torch.tensor([[4.5, 1.8, 1.5]] * 3 + [[.6, .6, 1.75], [1.8, .6, 1.7]])
    segments = []
    for y in (-6., -3.5, 0., 3.5, 6.):
        for x in range(-50, 75, 5):
            segments.append([[x, y], [x + 2.5, y], [x + 5., y]])
    pos = torch.tensor(segments)
    m = len(pos)
    # Orient opposing boundaries so the drivable area is between them.
    road_edges = [torch.tensor([[-80., -6., 0.], [120., -6., 0.]]),
                  torch.tensor([[120., 6., 0.], [-80., 6., 0.]])]
    data = {
        'scenario_id': 'synthetic_demo', 'afm_cache_version': 2,
        'agent': {'num_nodes': n, 'valid_mask': torch.ones(n, steps, dtype=torch.bool),
                  'role': torch.zeros(n, 3, dtype=torch.bool),
                  'id': torch.arange(1, n + 1, dtype=torch.long),
                  'type': torch.tensor([0, 0, 0, 1, 2], dtype=torch.uint8),
                  'position': position, 'velocity': velocity, 'heading': heading, 'shape': shape},
        'map_save': {'traj_pos': pos, 'traj_theta': torch.zeros(m)},
        'pt_token': {'num_nodes': m, 'type': torch.zeros(m, dtype=torch.uint8),
                     'pl_type': torch.zeros(m, dtype=torch.uint8),
                     'light_type': torch.zeros(m, dtype=torch.uint8)},
        'road_edges': road_edges,
    }
    with (output / 'synthetic_demo.pkl').open('wb') as handle:
        pickle.dump(data, handle)

    # Also emit a raw Scenario protobuf, exercising the preprocessing entry point.
    from waymo_open_dataset.protos import scenario_pb2
    scenario = scenario_pb2.Scenario(scenario_id='synthetic_raw_demo', current_time_index=10)
    scenario.timestamps_seconds.extend(t * .1 for t in range(11))
    for i in range(n):
        track = scenario.tracks.add(id=i + 1, object_type=int(data['agent']['type'][i]) + 1)
        for t in range(11):
            track.states.add(center_x=float(position[i, t, 0]), center_y=float(position[i, t, 1]),
                             center_z=0., length=float(shape[i, 0]), width=float(shape[i, 1]),
                             height=float(shape[i, 2]), heading=0., velocity_x=float(speeds[i]),
                             velocity_y=0., valid=True)
    scenario.sdc_track_index = 0
    for idx, y in enumerate((-3.5, 0., 3.5)):
        lane = scenario.map_features.add(id=100 + idx).lane
        lane.type = 2
        for x in range(-80, 121):
            lane.polyline.add(x=x, y=y, z=0.)
    for idx, edge in enumerate(road_edges):
        item = scenario.map_features.add(id=200 + idx).road_edge
        item.type = 1
        a, b = edge.tolist()
        for t in range(201):
            item.polyline.add(x=a[0] + (b[0] - a[0]) * t / 200, y=a[1], z=0.)
    for _ in range(11):
        scenario.dynamic_map_states.add()
    (output / 'synthetic_raw_demo.pb').write_bytes(scenario.SerializeToString())
    print(f'Created {output / "synthetic_demo.pkl"} and synthetic_raw_demo.pb')


if __name__ == '__main__':
    main()
