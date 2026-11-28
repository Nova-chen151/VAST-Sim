"""Attempt-local GPU samples; no model imports or global GPU manipulation."""
import argparse
import csv
import io
import json
import subprocess
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--gpu-ids', required=True)
a = p.parse_args()
query = subprocess.check_output(['nvidia-smi', '--id=' + a.gpu_ids, '--query-gpu=uuid', '--format=csv,noheader'], text=True)
uuids = set(query.splitlines())
with a.out.open('a', buffering=1) as stream:
    while True:
        sample_id = time.time_ns()
        sample_time = time.time()
        result = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory,process_name', '--format=csv,noheader,nounits'], text=True, capture_output=True)
        for row in csv.reader(io.StringIO(result.stdout)):
            if len(row) != 4 or row[0].strip() not in uuids:
                continue
            uuid, pid, memory, name = [x.strip() for x in row]
            try:
                command = Path('/proc', pid, 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
            except OSError:
                command = name
            role = next((role for key, role in [('rasta_worker','rasta'), ('driver_entry','ego'), ('alpasim_extra_ego','ego'), ('pycena','renderer'), ('alpasim_physics','physics')] if key in command), 'unknown')
            stream.write(json.dumps(dict(sample_id=sample_id, time_epoch=sample_time, gpu_uuid=uuid, pid=int(pid), memory_mib=float(memory) if memory.replace('.','',1).isdigit() else None, role=role, command=command)) + '\n')
        time.sleep(1)
