#!/usr/bin/env python3
"""Build or verify the release's portable SHA-256 and link inventory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

def read_digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def entries(root,group):
    path=root/group
    if path.is_symlink():
        yield path
    elif path.is_dir():
        for p in sorted(path.iterdir()):
            if p.name not in ("__pycache__",) and not p.name.endswith(".pyc"):
                yield from entries(root,p.relative_to(root))
    else:
        yield path

def describe(root,path):
    name=path.relative_to(root).as_posix()
    if path.is_symlink():
        target=os.readlink(path)
        if Path(target).is_absolute():
            raise ValueError(f"Absolute asset link: {name}")
        path.resolve(strict=True).relative_to(root)
        return dict(path=name, symlink=target)
    if not path.is_file(): raise FileNotFoundError(path)
    return dict(path=name,bytes=path.stat().st_size,sha256=read_digest(path))

def verify_one(root,rec):
    actual=describe(root,root/rec['path'])
    if actual!=rec:
        raise ValueError(f"Asset differs from manifest: {rec['path']}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["build","check"])
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--group",action="append",default=[])
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    root=a.root.resolve()
    with ThreadPoolExecutor(a.workers) as pool:
        if a.mode=="build":
            if not a.group:return p.error("Specify bundle-relative groups")
            paths=[p for g in a.group for p in entries(root,Path(g))]
            data=[x for x in pool.map(lambda p:describe(root,p),paths)]
            if len({r['path'] for r in data})!=len(data):
                raise ValueError("Duplicate asset paths")
            a.manifest.write_text(json.dumps(data,indent=2)+"\n")
        else:
            data=json.loads(a.manifest.read_text())
            for _ in pool.map(lambda r:verify_one(root,r), data):pass
            print(f"Verified {len(data)} entries under {root}")

if __name__=="__main__":main()
