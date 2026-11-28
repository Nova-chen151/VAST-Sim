#!/usr/bin/env python3
"""Install pinned CUDA extensions beside (never into) the immutable base runtime.

Obtain the three official wheels listed below first. Installation is offline.
Run this filesystem-intensive command within a Slurm allocation on HPC.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import zipfile

WHEELS = {
    'torch_cluster-1.6.3+pt24cu121-cp311-cp311-linux_x86_64.whl':
        '3b578cb82a17249268370e6448e1b7b2be201d6d350a903baac60aeda61a3b78',
    'torch_scatter-2.1.2+pt24cu121-cp311-cp311-linux_x86_64.whl':
        '364286ca7ea60da394ceab08746fccfe0a45c182e3ac6990e9e056dad9328074',
    'mamba_ssm-2.2.6.post3+cu12torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl':
        'c30be9d8324f885f823446a04edce0d2702ae1603997edd4b7e181a4c646aa61',
}
SOURCES = [
    'https://data.pyg.org/whl/torch-2.4.0+cu121.html',
    'https://github.com/state-spaces/mamba/releases/tag/v2.2.6.post3',
]
MAMBA_SOURCE_SHA256 = 'a15cb544d6e64e8c1097cef57c0a77b0c7dc464bf8326d85f9928c393ad77e00'


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def install(root, wheels, expected=None, mamba_build=None):
    root=Path(root).resolve();wheels=Path(wheels).resolve()
    expected=WHEELS if expected is None else expected
    target=root/'runtime/vast_cuda80'
    if target.exists():raise FileExistsError('Overlay already exists; preserve it: '+str(target))
    for name,sha in expected.items():
        if digest(wheels/name)!=sha:raise ValueError('Wheel checksum mismatch: '+name)
    build_receipt=None
    if mamba_build is not None:
        mamba_build=Path(mamba_build).resolve()
        build_receipt=json.loads((mamba_build/'build_receipt.json').read_text())
        if build_receipt['source_sha256']!=MAMBA_SOURCE_SHA256:
            raise ValueError('Mamba build source does not match the pinned release')
        extension=mamba_build/build_receipt['extension']
        if extension.parent!=mamba_build or not extension.name.startswith('selective_scan_cuda.') or extension.suffix!='.so':
            raise ValueError('Invalid Mamba extension path')
        if digest(extension)!=build_receipt['extension_sha256']:
            raise ValueError('Mamba built extension checksum mismatch')
    target.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.vast_cuda80.',dir=target.parent))
    try:
        for name in expected:
            with zipfile.ZipFile(wheels/name) as archive:
                for member in archive.infolist():
                    path=Path(member.filename)
                    if path.is_absolute() or '..' in path.parts or (member.external_attr>>16)&0o170000==0o120000:
                        raise ValueError('Unsafe wheel member: '+member.filename)
                    if build_receipt is not None and path.name.startswith('selective_scan_cuda.') and path.suffix=='.so':
                        continue
                    archive.extract(member,stage)
        if build_receipt is not None:
            shutil.copy2(extension,stage/extension.name)
        files={str(p.relative_to(stage)):digest(p) for p in stage.rglob('*') if p.is_file()}
        (stage/'VAST_OVERLAY.json').write_text(json.dumps({
            'target':'sm_80', 'python':'3.11', 'torch':'2.4.1+cu121',
            'cxx11abi':False,'wheels':expected,'sources':SOURCES,'files':files,
            'mamba_source_build':build_receipt,
        },indent=2)+'\n')
        os.rename(stage,target)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return target


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--wheels',type=Path,required=True)
    p.add_argument('--mamba-build',type=Path,help='directory made by build_ampere_mamba.sh on hosts older than GLIBC 2.32')
    args=p.parse_args();print(install(args.root,args.wheels,mamba_build=args.mamba_build))
