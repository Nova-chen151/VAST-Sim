"""NuRec actual body-centre observations -> native RASTA cache-v2 inputs.

No recorded future enters this module. Static raw map semantics and observed
history are separate. Unknown traffic signals remain unknown (never green).
"""
import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path
import numpy as np

HISTORY_STEPS = 11
DT_US = 100000
VERSION = 'nurec_rasta_observed_history_v1_20261028'


def stable_id(oid):
    if oid == 'EGO':
        return -1
    return int.from_bytes(hashlib.sha256(str(oid).encode()).digest()[:8], 'little') & ((1 << 63)-1)


def observed_scene(payload, map_cache):
    import torch
    from vast.scene import history_scene
    ids = payload['ids']
    if len(ids) != len(set(ids)) or 'EGO' not in ids:
        raise ValueError('Missing/duplicate observed identities')
    p = np.asarray(payload['poses'], dtype=np.float64)
    valid = np.asarray(payload['valid'], dtype=bool)
    dims = np.asarray(payload['lwh'], dtype=np.float64)
    ts = np.asarray(payload['timestamps_us'], dtype=np.int64)
    anchor = int(payload['history_end_us'])
    if p.ndim != 3 or p.shape != (len(ids), len(ts), 4) or valid.shape != p.shape[:2]:
        raise ValueError('Observed pose/validity shape mismatch')
    if len(ts) < 11 or ts[-1] != anchor or not np.all(np.diff(ts) == DT_US):
        raise ValueError('RASTA requires 10 Hz actual history ending at anchor')
    types = np.asarray(payload['agent_types'], dtype=np.int64)
    if types.shape != (len(ids),) or dims.shape != (len(ids), 3):
        raise ValueError('Identity/type/dimension mismatch')
    rows = [i for i in range(len(ids)) if valid[i, -11:].all() and 0 <= types[i] <= 2]
    model_ids = [ids[i] for i in rows]
    if not set(payload['predict_ids']).issubset(model_ids):
        raise ValueError('Controlled actor lacks native observed history/type')
    history = p[rows, -11:]
    if not np.isfinite(history).all() or not np.isfinite(dims[rows]).all() or np.any(dims[rows] <= 0):
        raise ValueError('Nonfinite actual input or nonpositive dimensions')
    velocity = np.diff(history[..., :2], axis=1)/.1
    first = velocity[:, :1].copy()
    if len(ts) > 11:
        for j,i in enumerate(rows):
            if valid[i,-12] and np.isfinite(p[i,-12]).all():
                first[j,0]=(p[i,-11,:2]-p[i,-12,:2])/.1
    velocity=np.concatenate((first,velocity),axis=1)
    native_ids=[stable_id(oid) for oid in model_ids]
    if len(native_ids)!=len(set(native_ids)):
        raise ValueError('Native integer identity collision')
    role=np.zeros((len(rows),3),bool);role[model_ids.index('EGO'),0]=True
    raw=dict(scenario_id=payload['scene_id'],afm_cache_version=2,
        agent=dict(id=native_ids,shape=dims[rows],type=types[rows],
                   position=history[...,:3],heading=history[...,3],velocity=velocity,
                   valid_mask=np.ones((len(rows),11),bool),role=role),
        map_save=map_cache['map_save'],pt_token=map_cache['pt_token'])
    scene=history_scene(raw)
    return scene, model_ids, dict(version=VERSION,anchor_us=anchor,
        timestamps_us=ts[-11:].tolist(),model_ids=model_ids,native_ids=native_ids,
        body_reference='AlpaSim observed AABB centre; no rig/rear-axle offset',
        heading='radians CCW about world +Z, +X forward',units='metres',
        history_sha256=hashlib.sha256(history.tobytes()).hexdigest(),
        velocity_source='actual displacement / actual 100000 us; first frame uses preceding observed pose when valid',
        future_gt_used=False,normalization='checkpoint-matched afm_womd.yaml; native ActionNormalizer')


def _dense(points):
    a=np.asarray(points,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]<2 or len(a)<2 or not np.isfinite(a).all(): return None
    keep=np.r_[True,np.linalg.norm(np.diff(a[:,:2],axis=0),axis=1)>1e-6];a=a[keep]
    if len(a)<2:return None
    s=np.r_[0.,np.linalg.norm(np.diff(a[:,:2],axis=0),axis=1).cumsum()]
    grid=np.unique(np.r_[np.arange(0,s[-1],1.),s])
    return np.stack([np.interp(grid,s,a[:,j]) for j in range(a.shape[1])],-1)


def native_marking_type(style):
    style=str(style).upper()
    broken='DASH' in style or 'BROKEN' in style
    solid='SOLID' in style
    if broken and not solid:return 6  # WOMD broken double also collapses to BROKEN.
    if 'DOUBLE' in style or (broken and solid):return 8
    if solid:return 7
    return None


def native_map(scene_assets, usdz_path):
    """Preserve measured polylines; native tokenization uses 0.5m/5m chunks.

    NuRec has no WOMD freeway enum in this map: motor lanes map to the native
    UNDEFINED/SURFACE_STREET category. Unknown line styles are omitted and
    counted. We never turn lane rails into physical curbs.
    """
    import torch
    import pyarrow.parquet as pq
    from vast.utils.preprocess import preprocess_map, get_polylines_from_polygon
    root=Path(scene_assets)
    with gzip.open(root/'map_portable.json.gz','rt') as f: portable=json.load(f)
    if portable['units']!='world_metres':raise ValueError('Unsupported map units')
    source=str(Path(usdz_path).resolve())
    polylines=[];counts={};omitted={}; source_ids=[]
    def add(points,point_type,poly_type,fid):
        points=_dense(points)
        if points is None:return
        polylines.append((points[:,:2],point_type,poly_type));source_ids.append(str(fid))
        counts[str(poly_type)]=counts.get(str(poly_type),0)+1
    def xyz(q):return [[v['x'],v['y'],v['z']] for v in q]
    with zipfile.ZipFile(source) as archive:
        prefix=next((k for k in ('clipgt','map_data','fastmap') if k+'/lane.parquet' in archive.namelist()),None)
        if prefix is None:raise ValueError('No supported NuRec source map tables')
        def rows(kind):
            name=prefix+'/'+kind+'.parquet'
            return pq.read_table(io.BytesIO(archive.read(name)),use_threads=False).to_pylist() if name in archive.namelist() else []
        raw_lanes={str(x['key']['map_id']):x['lane'] for x in rows('lane')}
        for lane in portable['lanes']:
            raw=raw_lanes.get(str(lane['id']),{})
            vehicles=raw.get('vehicle_types',[])
            typ=3 if vehicles and all(v in ('BICYCLE','BIKE') for v in vehicles) else 1
            add(np.asarray(lane['center'])[:,:3],typ,0,lane['id'])
        for item in rows('road_boundary'):
            row=item['road_boundary'];add(xyz(row['location']),4,1,item['key']['map_id'])
        for item in rows('road_island'):
            ps=xyz(item['road_island']['location'])
            if len(ps)>=3:
                if ps[0]!=ps[-1]:ps.append(ps[0])
                add(ps,5,1,item['key']['map_id'])  # Explicit non-drivable median edge.
        for item in rows('lane_line'):
            row=item['lane_line'];points=xyz(row['line_rail']);styles=row.get('styles',[])
            # A mixed marking is split into its real segments, not assigned one type.
            groups=[]
            for i in range(len(points)-1):
                style=str(styles[min(i,len(styles)-1)] if styles else 'UNKNOWN').upper()
                typ=native_marking_type(style)
                if typ is None:omitted[style]=omitted.get(style,0)+1;continue
                if groups and groups[-1][0]==typ and groups[-1][2]==i:
                    groups[-1][1].append(points[i+1]);groups[-1][2]=i+1
                else:groups.append([typ,[points[i],points[i+1]],i+1])
            for typ,ps,_ in groups:add(ps,typ,2,item['key']['map_id'])
        for item in rows('crosswalk'):
            ps=xyz(item['crosswalk']['location'])
            if len(ps)==4:add(get_polylines_from_polygon(np.asarray(ps)),9,3,item['key']['map_id'])
            else:omitted['non_quadrilateral_crosswalk']=omitted.get('non_quadrilateral_crosswalk',0)+1
    if not polylines:raise ValueError('No real native map features; no fake map token inserted')
    positions=[];types=[];links=[];poly_types=[]
    for i,(points,typ,poly) in enumerate(polylines):
        positions.append(torch.tensor(points,dtype=torch.float32));types.extend([typ]*len(points));links.extend([i]*len(points));poly_types.append(poly)
    data={'map_polygon':dict(num_nodes=len(polylines),type=torch.tensor(poly_types),light_type=torch.zeros(len(polylines),dtype=torch.long)),
          'map_point':dict(position=torch.cat(positions),type=torch.tensor(types)),
          ('map_point','to','map_polygon'):dict(edge_index=torch.tensor([list(range(len(types))),links]))}
    result=preprocess_map(data)
    if not len(result['pt_token']['type']) or torch.all(result['map_save']['traj_pos']==60000):raise ValueError('Native map tokenization empty')
    result['metadata']=dict(version=VERSION,source=source,portable_map_sha256=hashlib.sha256((root/'map_portable.json.gz').read_bytes()).hexdigest(),
        source_feature_counts=counts,source_ids=source_ids,omitted=omitted,traffic_light_state='not observed; NO_LANE_STATE token',
        lane_semantics='motor lane -> WOMD undefined/surface street; explicit bicycle lane -> bike',coordinate_frame='NuRec world XYZ metres, Z up',
        map_token_count=len(result['pt_token']['type']))
    return result,portable
