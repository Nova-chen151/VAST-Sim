"""Encode only the saved camera frames within the actual execution window."""
import argparse
import io
import json
from pathlib import Path
import statistics
import subprocess
import tempfile

import imageio_ffmpeg
from PIL import Image
from asl_records import records

from export_bev import selected_status, digest


def export(task, out):
    _, _, status = selected_status(Path(task["case_dir"]))
    run=Path(status["run"])
    asl,=run.glob("rollouts/*/*/rollout.asl")
    termination=json.loads(asl.with_name("termination.json").read_text())
    start,end=task["render_start_us"],termination["timestamp_us"]
    by_camera={}
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="camera-frames.") as temp:
        root=Path(temp)
        for record in records(asl):
            if record.WhichOneof("log_entry")!="driver_camera_image": continue
            frame=record.driver_camera_image.camera_image
            if not start<=frame.frame_end_us<=end: continue
            name=frame.logical_id
            if not name.replace("_","").isalnum(): raise ValueError(f"Unsafe camera name {name!r}")
            if frame.frame_end_us in by_camera.setdefault(name,{}): continue
            b=frame.image_bytes
            with Image.open(io.BytesIO(b)) as im:
                ext={"JPEG":"jpg","PNG":"png"}[im.format]
            path=root/f"{name}-{frame.frame_end_us}.{ext}"
            path.write_bytes(b)
            by_camera[name][frame.frame_end_us]=path
        if not by_camera:
            raise ValueError("No camera frames in the recorded execution window")
        available=[]
        for cam, tracks in sorted(by_camera.items()):
            frames=sorted(tracks.items())
            times=[x[0] for x in frames]
            if len(frames)==1:
                durations=[33333]
            else:
                durations=[b-a for a,b in zip(times,times[1:])]
                durations.append(min(int(statistics.median(durations)),max(1,end-times[-1])))
            index=root/f"{cam}.ffconcat"
            # ffconcat uses each real frame once. Do not duplicate a terminal frame.
            index.write_text("ffconcat version 1.0\n"+"".join(
                f"file '{p}'\noption framerate 1000\nduration {dt/1e6:.6f}\n"
                for (_,p),dt in zip(frames,durations)))
            target=out/f"{cam}.mp4"
            pending=out/f".{cam}.partial.mp4"
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-y","-f","concat",
                            "-safe","0","-i",str(index),"-fps_mode","vfr","-vf","pad=ceil(iw/2)*2:ceil(ih/2)*2",
                            "-pix_fmt","yuv420p","-c:v","libx264","-threads","2","-crf","18","-movflags","+faststart",str(pending)],check=True)
            reader=imageio_ffmpeg.read_frames(str(pending)); meta=next(reader)
            if sum(1 for _ in reader)!=len(frames):
                raise ValueError(f"Encoded frame count differs from saved images for {cam}")
            pending.replace(target)
            available.append(dict(camera=cam, frames=len(frames), first_us=times[0],last_us=times[-1],
                                  file=target.name,sha256=digest(target),size=meta["size"]))
    (out/"cameras.json").write_text(json.dumps(dict(renderer=task.get("renderer"),cameras=available,
                                               source_asl_sha256=digest(asl)),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output-root",type=Path,required=True)
    a=p.parse_args()
    task,=json.loads(a.manifest.read_text())["tasks"]
    export(task,a.output_root/task["scene_uuid"]/"cameras")
