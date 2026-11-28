"""Check imports; optionally validate an external materialized EMA checkpoint."""
import argparse,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path);p.add_argument('--device',default='cuda:0');a=p.parse_args()
import torch,torch_geometric,torch_cluster,torch_scatter,lightning,omegaconf
from vast.model.vast_model import VASTSim
from mamba_ssm import Mamba
if a.checkpoint:
 from vast.runtime import load_model
 _,_,meta=load_model(a.checkpoint,root/'assets/womd_stats.yaml',root/'vast/tokens/map_traj_token5.pkl',device=a.device)
 print(json.dumps(meta,indent=2))
else:print('VAST-Sim dependency imports passed; no checkpoint was loaded.')
