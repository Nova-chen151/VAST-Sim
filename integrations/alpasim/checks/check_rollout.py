"""Record acceptance evidence for the installed bundle, independent of the launch account."""
from pathlib import Path
import argparse
import hashlib
import json

def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def validate_terminal(task, terminal):
    if not terminal.get('valid_terminal') or not terminal.get('terminal_actor_poses_logged'):
        raise ValueError('Missing validated terminal actor state')
    end = terminal['timestamp_us']
    if end <= task['observation_start_us']:
        raise ValueError('No post-warmup closed-loop execution')
    status = terminal['status']
    if status not in ('collision_terminal', 'time_limit_no_collision'):
        raise ValueError('Unexpected termination status: '+status)
    if status == 'time_limit_no_collision' and end < task['observation_end_us'] - task['control_timestep_us']:
        raise ValueError('Time-limit termination precedes the configured final control tick')


def main():
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    a=p.parse_args()
    cam=a.run.resolve()
    task,=read(cam/"manifest.json")["tasks"]
    path=Path(task["case_dir"])
    assert path.parent.parent == cam, "Run path escapes campaign"
    successful=[x for f in path.glob("attempt_*_status.json") if (x:=read(f))["returncode"]==0]
    assert len(successful)==1, successful
    run=Path(successful[0]["run"])
    model=dict(line.split("=",1) for line in (run/"run-result.txt").read_text().splitlines() if "=" in line)
    assert model["model"]==task["ego_model"] and model["runtime_status"]=="0"
    asl,=run.glob("rollouts/*/*/rollout.asl")
    assert asl.stat().st_size>0
    t=read(asl.with_name("termination.json"))
    validate_terminal(task, t)
    from check_smoke import inspect
    driver_plans, camera_frames = inspect(asl, task["observation_start_us"], t["timestamp_us"])
    worker=[json.loads(l) for l in (run/"prior_worker/audit.jsonl").open()]
    publications=[r for r in worker if r["event"]=="inference_complete" and r["ids"] and "EGO" not in r["ids"]]
    anchors=[r.get("history_end_us") or r["execution_contract"]["anchor_us"] for r in publications]
    assert publications and all(x<y for x,y in zip(anchors,anchors[1:]))
    feedback=[e for row in worker if row["event"]=="actual_feedback_matches_publication" for e in row["xy_error_m"].values()]
    assert feedback, "No confirmed closed-loop prior feedback"
    evidence=[json.loads(l) for l in (run/"traffic_audit/traffic_audit.jsonl").open()]
    if task["renderer_backend"]=="omnidreams":
        assert any(l["event"]=="committed_feedback_sampling" and l["future_used"] is False for l in evidence)
        assert "omnidreams-sv-2steps-chunk2-loc6-lightvae-lighttae-perf" in (run/"renderer.log").read_text()
    vid=cam/"videos"/task["scene_uuid"]
    bev=read(vid/"media_index.json")
    assert bev["asl_sha256"]==sha(asl) and bev["actual_end_us"]==t["timestamp_us"]
    assert bev["bev"]["status"]=="ok" and bev["bev"]["terminal_frame_included"]
    cameras=read(vid/"cameras/cameras.json")
    assert cameras["cameras"] and cameras["source_asl_sha256"]==bev["asl_sha256"]
    for c in cameras["cameras"]:
        assert c["last_us"]<=t["timestamp_us"] and sha(vid/"cameras"/c["file"])==c["sha256"]
    allocation_log=cam/"logs"/f"slurm-{model.get('job_id',successful[0]['slurm_job_id'])}.log"
    capture=dict(status="pass",renderer=task["renderer_backend"],ego=task["ego_model"],
                 job=successful[0]["slurm_job_id"],scene_uuid=task["scene_uuid"],
                 closed_loop_s=t["time_s"],termination=t["status"],
                 configured_end_us=task["observation_end_us"], actual_end_us=t["timestamp_us"],
                 driver_plans=driver_plans, camera_frames=camera_frames,
                 publications=len(publications),feedback_observations=len(feedback),max_feedback_error_m=max(feedback),
                 bev_frames=bev["bev"]["frame_count"],cameras=len(cameras["cameras"]),source_asl_sha256=bev["asl_sha256"],
                 allocation_log=allocation_log.name,manifest_sha256=sha(cam/"manifest.json"))
    print(json.dumps(capture,indent=2)+"\n",end="")

if __name__=="__main__":main()
