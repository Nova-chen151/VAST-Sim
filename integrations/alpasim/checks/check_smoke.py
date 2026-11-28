"""Check inference, camera and actual traffic feedback in a short offline rollout."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from asl_records import records

def read(p):
    return json.loads(p.read_text())

def inspect(asl,start,end):
    names=Counter()
    frames=Counter()
    cur_time=None
    for msg in records(asl):
        key=msg.WhichOneof("log_entry")
        if key=="driver_request":
            cur_time=msg.driver_request.time_now_us
        if key=="driver_return" and cur_time is not None and start<=cur_time<=end and msg.driver_return.trajectory.poses:
            names["closed_loop_plans"]+=1
        if key=="driver_camera_image":
            f=msg.driver_camera_image.camera_image
            if start<=f.frame_end_us<=end and f.image_bytes:
                frames[f.logical_id]+=1
    if names["closed_loop_plans"]<1 or not frames:
        raise ValueError(f"No recorded closed-loop driver/camera evidence: {names}, {frames}")
    return names["closed_loop_plans"],frames

def main():
    p=argparse.ArgumentParser()
    p.add_argument("campaign",type=Path)
    a=p.parse_args()
    root=a.campaign.resolve()
    t,=read(root/"manifest.json")["tasks"]
    assert t["smoke"]
    ok=[s for f in Path(t["case_dir"]).glob("attempt_*_status.json") if (s:=read(f))["returncode"]==0]
    status,=ok
    run=Path(status["run"])
    assert run.is_relative_to(root)
    vals=dict(l.split("=",1) for l in (run/"run-result.txt").read_text().splitlines() if "=" in l)
    assert vals["runtime_status"]=="0" and vals["model"]==t["ego_model"]
    asl,=run.glob("rollouts/*/*/rollout.asl")
    terminal=read(asl.with_name("termination.json"))
    assert terminal["valid_terminal"] and terminal["timestamp_us"]>=t["observation_start_us"]
    count,frames=inspect(asl,t["observation_start_us"],terminal["timestamp_us"])
    worker=[json.loads(l) for l in (run/"prior_worker/audit.jsonl").open()]
    plans=[r for r in worker if r["event"]=="inference_complete" and r["ids"] and "EGO" not in r["ids"]]
    feedback=[x for r in worker if r["event"]=="actual_feedback_matches_publication" for x in r["xy_error_m"].values()]
    assert plans and feedback, (len(plans),len(feedback))
    if t["renderer_backend"]=="omnidreams":
        assert any(r.get("event")=="committed_feedback_sampling" and r.get("future_used") is False
                 for l in (run/"traffic_audit/traffic_audit.jsonl").open() if (r:=json.loads(l)))
    print(json.dumps(dict(status="passed",renderer=t["renderer_backend"],ego=t["ego_model"],
                          slurm_job=status["slurm_job_id"],closed_loop_s=terminal["time_s"],
                          driver_plans=count,camera_frames=frames,prior_publications=len(plans),
                          feedback_observations=len(feedback),feedback_max_error_m=max(feedback)),indent=2))
if __name__=="__main__":main()
