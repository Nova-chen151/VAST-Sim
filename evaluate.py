"""Score generated joint NPZ rollouts against separate WOMD GT caches."""
from pathlib import Path
import argparse,json,pickle

def validate_coverage(predictions, gt_dir):
    files = sorted(Path(predictions).glob('*.npz'))
    expected = {p.stem for p in Path(gt_dir).glob('*.pkl')}
    actual = {p.stem for p in files}
    if not expected or actual != expected:
        raise ValueError(f'Scenario coverage mismatch: missing={sorted(expected-actual)[:10]}, '
                         f'extra={sorted(actual-expected)[:10]}; GT must define the expected set')
    return files

def validate_identity(path, prediction_id, ground_truth_id):
    from vast.contracts import scenario_id
    sid = scenario_id(prediction_id)
    if Path(path).stem != sid or str(ground_truth_id) != sid:
        raise ValueError('Scenario identity mismatch between filename, prediction and ground truth')
    return sid

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',required=True,type=Path)
    p.add_argument('--gt-dir',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--device',default='cuda:0')
    args=p.parse_args()
    import numpy as np
    import torch
    from third_party.wosac_fast_eval_tool.config import load_metrics_config
    from third_party.wosac_fast_eval_tool.scenario_gt_converter import gt_scenario_to_device
    from vast.contracts import scenario_id
    from third_party.wosac_fast_eval_tool.fast_sim_agents_metrics.metrics import (
        compute_scenario_metrics_for_bundle, aggregate_metrics_to_buckets)
    config=load_metrics_config(Path(__file__).resolve().parent/'third_party/wosac_fast_eval_tool/fast_sim_agents_metrics/challenge_2025_sim_agents_config.textproto',version='2025');rows=[]
    files=validate_coverage(args.predictions,args.gt_dir)
    for path in files:
        with np.load(path,allow_pickle=False) as z:
            sid=scenario_id(z['scenario_id'].item());ids=z['agent_ids'];xy=z['global_xy'];heading=z['heading'];height=z['z']
            if xy.ndim!=4 or xy.shape[1:3]!=(32,80):raise ValueError('Expected [agents,32,80,2] rollouts')
            states=np.concatenate([xy,height[...,None],heading[...,None]],axis=-1).transpose(1,0,2,3)
        # Ground truth is loaded only by the evaluator, never the generator.
        with (args.gt_dir/(sid+'.pkl')).open('rb') as f:gt=pickle.load(f)
        validate_identity(path,sid,gt['scenario_id'])
        gt=gt_scenario_to_device(gt,device=torch.device(args.device))
        bundle={'agent_id':torch.as_tensor(ids,device=args.device,dtype=torch.long),
                'simulated_states':torch.as_tensor(states,device=args.device,dtype=torch.float32)}
        metrics=compute_scenario_metrics_for_bundle(config,gt,bundle,'2025')
        buckets=aggregate_metrics_to_buckets(config,metrics)
        metrics.update({name:float(getattr(buckets,name)) for name in
                        ('realism_meta_metric','kinematic_metrics','interactive_metrics','map_based_metrics')})
        rows.append({'scenario_id':sid,**{k:float(v) for k,v in metrics.items()}})
    keys=[k for k in rows[0] if k!='scenario_id']
    result={'protocol':'local fast_2025; not official leaderboard scores','scenes':len(rows),
            'per_scene':rows,'mean':{k:sum(r[k] for r in rows)/len(rows) for k in keys}}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
