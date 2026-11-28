#!/usr/bin/env python3
"""Import an existing offline Alpasim bundle into VAST's classified asset layout.

No downloads or model execution. Hardlink mode shares immutable file contents on
one filesystem; copy mode is available for an independent physical copy. Sources
are never removed or edited. Existing mismatched destinations cause an error.
"""
from __future__ import annotations
from pathlib import Path, PurePosixPath
import argparse, hashlib, json, os, shutil, tempfile

# More specific prefixes precede their parents. None deliberately excludes the
# old model implementation: the canonical VAST code is the only traffic prior.
MAPPINGS = [
 ('assets/prior/model/natural_prior.ckpt','checkpoints/vast_sim/womd/best_ema.ckpt'),
 ('assets/prior/model/map_traj_token5.pkl','vast/tokens/map_traj_token5.pkl'),
 ('assets/prior/runtime',None),
 ('assets/prior/python','runtime/vast_python'),
 ('assets/alpasim/alpasim-source/data/drivers','checkpoints/ego/Alpamayo-R1'),
 ('assets/alpasim/hf_cache','checkpoints/shared/alpasim_hf_cache'),
 ('assets/alpasim/driver','third_party/ego_drivers/r1_native'),
 ('assets/alpasim','runtime/alpasim'),
 ('assets/scene/usdz','checkpoints/renderers/nurec'),
 ('assets/scene','assets/scenes'),
 ('drivers/deps/hf_cache','checkpoints/shared/ego_hf_cache'),
 ('drivers/deps','runtime/ego_deps'),
 ('drivers/alpamayo2_hub','checkpoints/shared/hub_views/alpamayo2'),
 ('drivers','third_party/ego_drivers'),
 ('OmniDreams/hf_cache','checkpoints/renderers/omnidreams'),
 ('OmniDreams/runtime/flashdreams.sif','runtime/omnidreams/flashdreams.sif'),
 ('OmniDreams/runtime/pipeline.py','third_party/omnidreams/pipeline.py'),
 ('OmniDreams/config','configs/alpasim/renderer_omnidreams'),
 ('Ego','checkpoints/ego'),('Shared','checkpoints/shared'),('weights','checkpoints/weights'),
]
VIEWS = {
 'runtime/alpasim/alpasim-source/data/drivers':'checkpoints/ego/Alpamayo-R1',
 'runtime/alpasim/hf_cache':'checkpoints/shared/alpasim_hf_cache',
 'runtime/ego_deps/hf_cache':'checkpoints/shared/ego_hf_cache',
 'checkpoints/shared/hub_views/alpamayo15/models--nvidia--Cosmos-Reason2-8B':'checkpoints/shared/hub_views/alpamayo2/models--nvidia--Cosmos-Reason2-8B',
 'checkpoints/shared/hub_views/alpamayo15/models--Qwen--Qwen3-VL-8B-Instruct':'checkpoints/shared/alpasim_hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct',
 'checkpoints/shared/hub_views/alpamayo15/models--Qwen--Qwen3-VL-2B-Instruct':'checkpoints/shared/alpasim_hf_cache/hub/models--Qwen--Qwen3-VL-2B-Instruct',
}

def destination(relative):
    name=PurePosixPath(relative).as_posix()
    if PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts:
        raise ValueError('Expected a safe bundle-relative path')
    for old,new in MAPPINGS:
        if name==old or name.startswith(old+'/'):
            return None if new is None else new+name[len(old):]
    return None

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def source_hashes(source):
    out={}
    for name in ('weights.lock.json','overlay.lock.json'):
        p=source/name
        if p.exists():
            for row in json.loads(p.read_text()):
                if 'sha256' in row and 'path' in row:out[row['path']]=row['sha256']
    p=source/'assets/ASSETS.sha256'
    if p.exists():
        for line in p.read_text().splitlines():
            h,rel=line.split('  ',1);out['assets/'+rel.removeprefix('./')]=h
    return out

def link_view(root,relative,target):
    dst=root/relative;src=root/target
    if not src.exists():return
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.is_symlink():
        if dst.resolve()!=src.resolve():raise FileExistsError(dst)
    elif dst.exists():raise FileExistsError(dst)
    else:dst.symlink_to(os.path.relpath(src,dst.parent))

def import_tree(source,root,mode='hardlink'):
    source,root=Path(source).resolve(),Path(root).resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    if not any((source / p).is_dir() for p in ('Ego','Shared','weights','OmniDreams','assets','drivers')):
        raise ValueError('Source contains no recognized asset directories')
    if root==source or root.is_relative_to(source) or source.is_relative_to(root):
        raise ValueError('Source and destination must be separate trees')
    hashes=source_hashes(source);records=[];links=[]
    for top in ('Ego','Shared','weights','OmniDreams','assets','drivers'):
        start=source/top
        if not start.exists():continue
        for folder,dirs,files in os.walk(start,followlinks=False):
            # Environment bytecode may be part of the offline runtime. Remove
            # caches only in model-source overlays, not inside Python runtimes.
            if top=='drivers' and '/deps/' not in str(folder):
                dirs[:]=[d for d in dirs if d not in ('.git','__pycache__')]
            dirs[:]=[d for d in dirs if d!='.git']
            for name in list(dirs)+files:
                p=Path(folder)/name
                rel=p.relative_to(source).as_posix();mapped=destination(rel)
                if mapped is None or name=='.DS_Store':
                    if name in dirs and mapped is None:
                        # Keep ancestors of a mapped prefix, prune only explicitly excluded prior code.
                        if rel=='assets/prior/runtime':dirs.remove(name)
                    continue
                q=root/mapped
                if not q.resolve(strict=False).is_relative_to(root):raise ValueError(f'Destination escapes root: {mapped}')
                if p.is_symlink():
                    links.append((p,q,rel));
                    if name in dirs:dirs.remove(name)
                elif p.is_dir():q.mkdir(parents=True,exist_ok=True)
                elif p.is_file():
                    q.parent.mkdir(parents=True,exist_ok=True)
                    method='copy'
                    if q.exists():
                        if os.path.samefile(p,q):method='hardlink'
                        elif p.stat().st_size!=q.stat().st_size or digest(p)!=digest(q):raise FileExistsError(q)
                        else:method='existing_identical'
                    elif mode=='hardlink' and mapped.startswith(('checkpoints/','runtime/')):
                        os.link(p,q);method='hardlink'
                    else:
                        # Publish only completed copies. link() is an atomic,
                        # no-overwrite publication on the supported POSIX filesystems.
                        fd,tmp=tempfile.mkstemp(prefix='.'+q.name+'.',suffix='.partial',dir=q.parent)
                        os.close(fd)
                        try:
                            shutil.copy2(p,tmp)
                            os.link(tmp,q)
                        finally:
                            Path(tmp).unlink(missing_ok=True)
                    records.append({'path':mapped,'source_relative':rel,'bytes':q.stat().st_size,
                                    'sha256':hashes.get(rel),'sha256_origin':'supplied_bundle_manifest' if rel in hashes else None,
                                    'storage':method,'same_inode_as_source':os.path.samefile(p,q)})
    for p,q,rel in links:
        actual=p.resolve(strict=True)
        if actual.is_relative_to(source):
            mapped=destination(actual.relative_to(source).as_posix())
            if mapped is None:raise ValueError(f'Link targets excluded content: {rel}')
            target=root/mapped
        elif str(actual).startswith(('/usr/','/lib/','/lib64/')):
            # Standard host loader/interpreter links are OS dependencies.
            target=actual
        else:raise ValueError(f'External non-system symlink in source: {rel}')
        q.parent.mkdir(parents=True,exist_ok=True)
        val=os.path.relpath(target,q.parent) if target.is_relative_to(root) else str(target)
        if q.is_symlink():
            if os.readlink(q)!=val:raise FileExistsError(q)
        elif q.exists():raise FileExistsError(q)
        else:q.symlink_to(val)
        records.append({'path':q.relative_to(root).as_posix(),'source_relative':rel,'kind':'symlink','target':val})
    for rel,target in VIEWS.items():link_view(root,rel,target)
    return records

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--mode',choices=('hardlink','copy'),default='copy')
    a=p.parse_args()
    for group in ('Ego','Shared','OmniDreams','assets','drivers','configs'):
        if not (a.source/group).is_dir():
            p.error('Offline bundle is missing required directory: '+group)
    records=import_tree(a.source,a.root,a.mode)
    target=a.root/'assets/import_manifest.json';target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps({'version':1,'mode':a.mode,'entries':records},indent=2)+'\n')
    weights=[r for r in records if r['path'].startswith('checkpoints/')]
    (a.root/'checkpoints/imported_files.json').write_text(json.dumps({'version':1,'files':weights},indent=2)+'\n')
    print(json.dumps({'imported_entries':len(records),'checkpoint_entries':len(weights),'mode':a.mode}))
if __name__=='__main__':main()
