#!/usr/bin/env python3
"""Offline VAST-Sim quickstart and reproducible job launcher."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile

from render_manifest import PACKAGE, render

MODELS = {
    "alpamayo-r1": ("Alpamayo-R1", "nurec omnidreams"),
    "alpamayo-1.5": ("Alpamayo-1.5", "nurec omnidreams"),
    "alpamayo2": ("Alpamayo2-Super", "nurec omnidreams"),
    "qwen-drive-sft": ("Qwen-Drive-SFT", "nurec"),
    "qwen-drive-rl": ("Qwen-Drive-RL", "nurec"),
    "simwam": ("SimWAM", "nurec omnidreams"),
    "drivewam": ("DriveWAM", "nurec omnidreams"),
    "transfuser": ("TransFuser", "nurec"),
    "vavam": ("VAVAM", "nurec omnidreams"),
}
SCENE = "31e55046-8717-4b57-bd9b-5dd01edf8f97"
EGOS = {
    "alpamayo-r1": ("checkpoints/ego/Alpamayo-R1/alpamayo1/Alpamayo-R1-10B/config.json",),
    "alpamayo-1.5": ("checkpoints/ego/Alpamayo-1.5/models--nvidia--Alpamayo-1.5-10B/model.safetensors.index.json",),
    "alpamayo2": ("checkpoints/ego/Alpamayo2/models--nvidia--Alpamayo2-Super/model.safetensors.index.json",
                 "checkpoints/ego/Alpamayo2/models--nvidia--Cosmos-Reason2-8B/model.safetensors.index.json"),
    "qwen-drive-sft": ("checkpoints/ego/Qwen-Drive/model.safetensors","checkpoints/ego/Qwen-Drive/perception/model.safetensors",
                       "checkpoints/ego/Qwen-Drive/planner-sft/model.safetensors"),
    "qwen-drive-rl": ("checkpoints/ego/Qwen-Drive/model.safetensors","checkpoints/ego/Qwen-Drive/perception/model.safetensors",
                      "checkpoints/ego/Qwen-Drive/planner-rl/model.safetensors"),
    "simwam": ("checkpoints/ego/SimWAM/weights/SimWAM-PAI-AV.pt","checkpoints/ego/SimWAM/fixed_text_context.pt","checkpoints/shared/Wan2.2/Wan2.2_VAE.pth"),
    "drivewam": ("checkpoints/ego/DriveWAM/online_checkpoint/transformer/diffusion_pytorch_model.safetensors",
                 "checkpoints/shared/LingBot-VA/vae/diffusion_pytorch_model.safetensors","checkpoints/shared/Qwen3-VL-8B/model.safetensors.index.json"),
    "transfuser": ("checkpoints/ego/TransFuser/model_0060.pth","checkpoints/ego/TransFuser/config.json"),
    "vavam": ("checkpoints/ego/VAVAM/VAM_width_1024_pretrained_139k.pt", "checkpoints/ego/VAVAM/VQ_ds16_16384_llamagen_decoder.jit"),
}
OMNI = (
    "integrations/alpasim/renderer_omnidreams.sh","runtime/omnidreams/flashdreams.sif",
    "third_party/omnidreams/pipeline.py",
    "checkpoints/renderers/omnidreams/hub/models--nvidia--omni-dreams-models/snapshots/253701787e2f99efec31aaab665d0d9e0cc1eb4a/single_view/2b_res720p_30fps_i2v_hdmap_distilled.pt",
    "checkpoints/renderers/omnidreams/hub/models--nvidia--Cosmos-Reason1-7B/snapshots/3210bec0495fdc7a8d3dbb8d58da5711eab4b423/model.safetensors.index.json",
    "checkpoints/renderers/omnidreams/hub/models--lightx2v--Autoencoders/snapshots/main/lightvaew2_1.pth",
    "checkpoints/renderers/omnidreams/hub/models--lightx2v--Autoencoders/snapshots/main/lighttaew2_1.pth",
)

def load(path):
    return json.loads(path.read_text())

def digest(path):
    with path.open("rb") as f: return hashlib.file_digest(f, "sha256").hexdigest()

def inside(root,path):
    path=path.resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f"Dependency is outside the release: {path}")
    return path

def checked(root,path):
    q=inside(root,root/path)
    if not q.is_file() or q.stat().st_size <= 0:
        raise ValueError(f"Expected nonempty bundle file: {path}")
    if q.name.endswith(".safetensors.index.json"):
        for shard in set(load(q)["weight_map"].values()):
            src=inside(root,q.parent/shard)
            if not src.is_file() or src.stat().st_size<=0:
                raise ValueError(f"Missing shard {src}")
    return q

def placement(backend, ego):
    if ego == "alpamayo2" or (backend == "omnidreams" and ego == "drivewam"):
        return "A800", "a800", 2
    if backend == "omnidreams" or ego == "drivewam":
        return "L40", "l40", 2
    return "L40", "l40", 1

def locate(root, args):
    if args.renderer not in MODELS[args.ego][1].split():
        raise ValueError(f"{args.renderer} does not support {args.ego} with its original model-input contract.")
    prof=root/"configs/alpasim"/args.renderer/args.ego
    cfg=load(checked(root,prof.relative_to(root)/"profile.json"))
    if cfg["backend"] != args.renderer or cfg["ego"] != args.ego:
        raise ValueError("Profile mismatch")
    for f,h in cfg["sha256"].items():
        path=checked(root,prof.relative_to(root)/f)
        if digest(path)!=h: raise ValueError(f"Edited profile file {path}")
    common=("runtime/alpasim/containers/alpasim-base-0.134.0.sif","runtime/alpasim/cache/alpasim-base-root-overlay.img",
            "checkpoints/vast_sim/womd/best_ema.ckpt","vast/tokens/map_traj_token5.pkl",
            f"checkpoints/renderers/nurec/{SCENE}/{SCENE}.usdz",f"assets/scenes/prepared/{SCENE}/bootstrap_v2.json")
    renderer = OMNI if args.renderer=="omnidreams" else ("runtime/alpasim/containers/nre-ga-26.04.sif",)
    for f in common+renderer+EGOS[args.ego]: checked(root,f)
    bind=shutil.which(args.container)
    if not args.files_only and not bind:
        raise ValueError(f"Container command not found: {args.container}")
    return prof,cfg,bind or args.container

def gpu_args(args):
    part,otype,num=placement(args.renderer,args.ego)
    return args.partition or part,args.gpu_type or otype, num

def setup(root,args):
    prof,cfg,container=locate(root,args)
    out=args.out.resolve()
    if out.exists(): raise FileExistsError(f"Choose a new run directory: {out}")
    if any(out.is_relative_to(root / part) for part in ("assets", "checkpoints", "runtime", "third_party", "configs", "integrations", "vast")):
        raise ValueError("Do not write run output into a read-only asset directory")
    alpa,prior,scene=root/"runtime/alpasim",root/"runtime/vast_python",root/"assets/scenes"
    base=load(PACKAGE/"manifest.template.json")
    task=base["tasks"][0]
    task.update(ego_model=cfg["model_id"],model=cfg["model_id"],model_display=MODELS[args.ego][0],
                renderer_backend=args.renderer,renderer=("NuRec" if args.renderer=="nurec" else "OmniDreams"),
                warmup_us=cfg["observation_start_us"]-cfg["render_start_us"],
                six_camera_rendering=(args.renderer=="nurec" and args.ego=="alpamayo-r1"),
                **{k:cfg[k] for k in ("duration_us","n_sim_steps","render_start_us","observation_start_us",
                                      "observation_end_us","control_timestep_us","seed")})
    smoke=bool(args.smoke)
    if smoke:
        # Preserve the renderer's own warm-up, camera and execution grids.
        # Only shorten the connected execution after handoff.
        dt=task["control_timestep_us"]
        intervals=12 if args.renderer=="nurec" else 5
        original=(task["observation_end_us"]-task["observation_start_us"])//dt
        task["n_sim_steps"] += intervals-original
        task["observation_end_us"]=task["observation_start_us"]+intervals*dt
        task["duration_us"]=task["observation_end_us"]-task["render_start_us"]
        task["smoke"]=True
    task["prior"]["anchor_us"]=task["observation_start_us"]
    task["gt_resolved_config"]["files"]={n:{"path":str(prof/n),"sha256":h} for n,h in cfg["sha256"].items() if n!="external-service.yaml"}
    if "external-service.yaml" in cfg["sha256"]:
        task["gt_extra_service_config"]={"path":str(prof/"external-service.yaml"),"sha256":cfg["sha256"]["external-service.yaml"]}
    camera_mode=task["six_camera_rendering"]
    gpu_count=gpu_args(args)[2]
    v={"VAST_ROOT":root, "VAST_RENDERER":args.renderer,"VAST_GPU_COUNT":gpu_count,"VAST_PROFILE_DIR":prof,
       "VAST_OMNI_IMAGE":root/"runtime/omnidreams/flashdreams.sif","ALPASIM_ROOT":alpa,"SINGULARITY_BIN":container,
       "UV_RUNTIME_ROOT":alpa/"uv","WARP_CACHE_DIR":out/"runtime_cache/warp",
       "DRIFT_A_ROOT":root,"DRIFT_A_PYTHON_ROOT":prior,"DRIFT_A_PYTHON":PACKAGE/"tools/prior_python.sh",
       "DRIFT_A_PRIOR":root/"checkpoints/vast_sim/womd/best_ema.ckpt","DRIFT_A_MAP_TOKENS":root/"vast/tokens/map_traj_token5.pkl",
       "PREPARED_ROOT":scene/"prepared","MAP_ROOT":scene/"bev_map","USDZ_PATH":root/"checkpoints/renderers/nurec"/SCENE/(SCENE+".usdz"),
       "RESULT_ROOT":out,"VIDEO_ROOT":out/"videos","DRIFT_A_TRAFFIC_ROOT":PACKAGE,
       "VAST_SMOKE":int(smoke),
       "HF_HUB_OFFLINE":1,"TRANSFORMERS_OFFLINE":1,"UV_OFFLINE":1,"PYTHONNOUSERSITE":1,"PYTHONDONTWRITEBYTECODE":1}
    drivers={"GT_EGO_DRIVER_SOURCE": root/"third_party/ego_drivers/r1_native/alpasim_driver" if camera_mode else root/"third_party/ego_drivers/frozen",
             "GT_EGO_SUPPORT_ROOT": root/"third_party/ego_drivers/r1_native/support" if camera_mode else root/"third_party/ego_drivers/support",
             "GT_NATIVE_PYTHON_OVERRIDE":alpa/"cache/python-overrides/casadi-3.7.2"}
    for folder in drivers.values(): inside(root,folder)
    strings={k:str(x) for k,x in v.items()}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as tmp:
        json.dump(base,tmp);tmp.flush()
        manifest=render(Path(tmp.name),out,strings,{k:str(x) for k,x in drivers.items()})
    (out/"offline.env").write_text("".join(f"export {k}={shlex.quote(x)}\n" for k,x in strings.items()))
    print(manifest,flush=True)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,required=True)
    sp=p.add_subparsers(dest="cmd",required=True)
    sp.add_parser("list")
    for command in ("check","run"):
        parser=sp.add_parser(command)
        parser.add_argument("--renderer",choices=("nurec","omnidreams"),default="nurec")
        parser.add_argument("--ego",choices=MODELS,default="alpamayo-r1")
        parser.add_argument("--container",default=os.getenv("SINGULARITY_BIN","singularity"))
        parser.add_argument("--files-only",action="store_true",help="Check paths without requiring the container executable on this node.")
        if command=="run":
            parser.add_argument("--out",type=Path,required=True)
            parser.add_argument("--partition")
            parser.add_argument("--account", help="Optional Slurm allocation account")
            parser.add_argument("--qos", help="Optional Slurm QOS")
            parser.add_argument("--nodelist", help="Optional compatible node selection")
            parser.add_argument("--gpu-type")
            parser.add_argument("--exclude", help="Optional Slurm node exclusions for your hardware profile.")
            parser.add_argument("--prepare-only",action="store_true")
            parser.add_argument("--smoke",action="store_true",help="Verify only the first connected seconds after warm-up.")
            parser.add_argument("--allocated",action="store_true",help="Use the current Slurm allocation, synchronously.")
        else:
            parser.set_defaults(partition=None,gpu_type=None)
    export=sp.add_parser("export")
    export.add_argument("--run",type=Path,required=True)
    a=p.parse_args()
    root=a.bundle.resolve()
    try:
        if a.cmd=="list":
            for k,v in MODELS.items(): print(k,v[1])
        elif a.cmd=="check":
            locate(root,a)
            part,gpu,n=gpu_args(a)
            print(f"Ready to prepare {a.renderer}/{a.ego}; default allocation: {part}, {n} x {gpu}")
        elif a.cmd=="run":
            out=setup(root,a)
            if not a.prepare_only:
                command=["bash",str(PACKAGE/"tools/vast_job.sh"),str(out/"offline.env")]
                if not a.allocated:
                    part,gpu,n=gpu_args(a)
                    command=["sbatch","--parsable","--job-name","vast-"+a.ego,
                             "--partition",part,"--gres",f"gpu:{gpu}:{n}","--ntasks",str(7*n),"--cpus-per-task","1","--mem","96G",
                             "--time","02:00:00","--output",str(out/"logs/slurm-%j.log"),
                             *(["--exclude",a.exclude] if a.exclude else []),
                             *(["--account",a.account] if a.account else []),
                             *(["--qos",a.qos] if a.qos else []),
                             *(["--nodelist",a.nodelist] if a.nodelist else []),*command[1:]]
                return subprocess.run(command,check=True).returncode
        else:
            command=["bash","-c",'source "$1"; exec bash "$DRIFT_A_TRAFFIC_ROOT/export_bev.sbatch"',
                     "vast",str(a.run.resolve()/"offline.env")]
            return subprocess.run(command,check=True).returncode
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        p.exit(2,f"{e}\n")
    return 0

if __name__=="__main__":sys.exit(main())
