"""Physical road support from source map semantics, independent of lane rules."""
import io
import json
import zipfile

import numpy as np

import pyarrow.parquet as pq
from shapely.geometry import Polygon, LineString, Point
from shapely.ops import unary_union


def adjacent_rail_seams(lanes):
    """Close digitization gaps only between explicitly adjacent lane rails.

    Both rails must describe the same span within 35 cm. Physical barriers
    are subtracted from the final road union after these strips are added.
    """
    by_id = {str(lane['id']): lane for lane in lanes if 'id' in lane}
    strips = []
    for lane in lanes:
        for side, opposite in [('left', 'right'), ('right', 'left')]:
            rail = lane.get(side + '_edge')
            if not rail or len(rail) < 2:
                continue
            a = LineString([p[:2] for p in rail])
            for oid in lane.get('adj_lanes_' + side, []):
                neighbor = by_id.get(str(oid))
                if neighbor is None:
                    continue
                other = neighbor.get(opposite + '_edge')
                if not other or len(other) < 2:
                    continue
                b = LineString([p[:2] for p in other])
                if a.hausdorff_distance(b) > .35:
                    continue
                points = list(b.coords)
                if a.project(Point(points[0])) > a.project(Point(points[-1])):
                    points.reverse()
                strip = Polygon(list(a.coords) + list(reversed(points)))
                if strip.is_valid and strip.area > 0:
                    strips.append(strip)
    return strips


def source_lane_connectors(lanes):
    """Measured endcap faces only for explicit, local, same-layer successors.

    Reuses the route builder's 2 m XY / .5 m Z connection guard. Both rails,
    not just centerlines, must meet it. The exact quadrilateral is shared by
    2-D footprint support and 3-D height; source islands/barriers are subtracted
    by their existing consumers. No buffer, convex hull or nearest-road link.
    """
    def aligned(lane):
        if not lane.get('left_edge') or not lane.get('right_edge'):return None
        left,right=np.array(lane['left_edge'],dtype=float,copy=True),np.array(lane['right_edge'],dtype=float,copy=True)
        if min(len(left),len(right))<2 or min(left.shape[1],right.shape[1])<3:return None
        if not np.isfinite(left).all() or not np.isfinite(right).all():return None
        center=np.asarray(lane.get('center',[]),dtype=float)
        if len(center)<2:return None
        for rail in (left,right):
            if np.linalg.norm(rail[0,:2]-center[0,:2])>np.linalg.norm(rail[-1,:2]-center[0,:2]):rail[:]=rail[::-1].copy()
        return left[:,:3],right[:,:3]
    by_id={str(l['id']):l for l in lanes};rails={key:aligned(l) for key,l in by_id.items()}
    pairs={(key,str(n)) for key,l in by_id.items() for n in l.get('next_lanes',[])}
    pairs.update((str(p),key) for key,l in by_id.items() for p in l.get('prev_lanes',[]))
    result=[]
    for a,b in sorted(pairs):
        if a not in rails or b not in rails or rails[a] is None or rails[b] is None:continue
        al,ar=rails[a];bl,br=rails[b]
        start,end=np.array([al[-1],ar[-1]]),np.array([bl[0],br[0]])
        if np.max(np.linalg.norm(start[:,:2]-end[:,:2],axis=1))>2.:continue
        if np.max(np.abs(start[:,2]-end[:,2]))>.5:continue
        ta=(al[-1]+ar[-1]-al[-2]-ar[-2])[:2];tb=(bl[1]+br[1]-bl[0]-br[0])[:2]
        if np.linalg.norm(ta)*np.linalg.norm(tb)<=1e-9 or ta@tb/(np.linalg.norm(ta)*np.linalg.norm(tb))<.5:continue
        # A crossing/branch whose paired endcaps turn inside out is not a seam.
        poly=Polygon([start[0,:2],start[1,:2],end[1,:2],end[0,:2]])
        if not poly.is_valid or poly.area<=1e-10:continue
        result.append(dict(id='source_endcap:'+a+':'+b,surface_kind='source_endcap',
            left_edge=[start[0].tolist(),end[0].tolist()],right_edge=[start[1].tolist(),end[1].tolist()],
            prev_lanes=[a],next_lanes=[b],source_lane_ids=[a,b],
            source='explicit_successor_predecessor; measured_same_layer_rail_endcaps'))
    return result


def load_semantics(usdz_path, portable):
    source = str(usdz_path)
    with zipfile.ZipFile(source) as archive:
        prefix = next((p for p in ('clipgt', 'map_data', 'fastmap')
                       if p + '/lane.parquet' in archive.namelist()), None)
        if prefix is None:
            return dict(source=source, available=False)
        def rows(name):
            path = prefix + '/' + name + '.parquet'
            if path not in archive.namelist():
                return []
            return pq.read_table(io.BytesIO(archive.read(path))).to_pylist()
        # Check source coordinates against the independently decoded lane map.
        lanes = {x['id']: x for x in portable['lanes']}
        errors = []
        for item in rows('lane'):
            lane = lanes.get(str(item['key']['map_id']))
            rail = item['lane']['left_rail']
            if lane and lane['left_edge'] and rail:
                q = rail[0]; p = lane['left_edge'][0]
                errors.append(((q['x']-p[0])**2+(q['y']-p[1])**2)**.5)
        if not errors or max(errors) > .05:
            raise ValueError('Physical road map and portable lanes use different coordinates')
        result = dict(source=source, available=True, coordinate_error_m=max(errors))
        for name in ('intersection_area', 'road_island', 'road_boundary'):
            result[name] = [dict(id=x['key']['map_id'], **x[name]) for x in rows(name)
                            if len(x[name]['location']) >= 2]
        def names(value):
            return [value] if isinstance(value,str) else (value or [])
        result['boundary_lane_pairs'] = sorted({(str(a),str(b))
            for item in rows('association') if item.get('key',{}).get('kind')=='ROAD_BOUNDARY_TO_LANE'
            for a in names(item.get('association',{}).get('subjects'))
            for b in names(item.get('association',{}).get('objects'))})
        result['supported_boundary_strips'],result['boundary_strip_rejections'] = source_boundary_strips(
            dict(portable,physical_road=result))
        return result


def source_boundary_strips(portable):
    """Original associated rail-to-curb spans, never a uniform road dilation.

    Uses the local-span/side/height guards from the existing
    evaluation/source/dac_road_surface.py::segment_strip. This adapter is for
    traffic feasibility; the official DAC evaluator is not modified.
    """
    sem=portable.get('physical_road',{})
    bounds={str(x['id']):x for x in sem.get('road_boundary',[])}
    lanes={str(x['id']):x for x in portable['lanes']}
    accepted,rejected=[],[]
    def attribute(values,n,i):
        values=values or []
        if len(values)==1:return values[0]
        if len(values)==n-1:return values[i]
        if len(values)==n and values[i]==values[i+1]:return values[i]
        return None
    for bid,lid in sem.get('boundary_lane_pairs',[]):
        boundary,lane=bounds.get(str(bid)),lanes.get(str(lid))
        if boundary is None or lane is None:continue
        left,right=lane.get('left_edge'),lane.get('right_edge')
        if not left or not right:continue
        left,right=np.asarray(left,dtype=float),np.asarray(right,dtype=float)
        if np.square(left[[0,-1],:2]-right[[-1,0],:2]).sum()<np.square(left[[0,-1],:2]-right[[0,-1],:2]).sum():right=right[::-1]
        lp=Polygon(list(left[:,:2])+list(right[::-1,:2]))
        if not lp.is_valid or lp.area<=0:continue
        width=lp.area/max(LineString(left[:,:2]).length,1e-8)
        vertices=boundary.get('location',[])
        if any(any(k not in p for k in ('x','y','z')) for p in vertices):continue
        boundary_xyz=np.asarray([[p['x'],p['y'],p['z']] for p in vertices],dtype=float)
        for side,rail in [('left',left),('right',right)]:
            for i,a in enumerate(zip(rail[:-1],rail[1:])):
                a=np.array(a);av=a[1,:2]-a[0,:2];length=np.linalg.norm(av)
                if length<=1e-8:continue
                tangent=av/length
                for j,b in enumerate(zip(boundary_xyz[:-1],boundary_xyz[1:])):
                    b=np.array(b);original_b=b.copy();bv=b[1,:2]-b[0,:2];blength=np.linalg.norm(bv)
                    if blength<=1e-8 or abs(float(tangent@(bv/blength)))<=.5:continue
                    stations=(b[:,:2]-a[0,:2])@tangent
                    if stations[1]<stations[0]:b,stations=b[::-1],stations[::-1]
                    lo,hi=max(0.,stations[0]),min(length,stations[1])
                    if hi-lo<=1e-8:continue
                    aa=np.array([a[0]+(a[1]-a[0])*s/length for s in (lo,hi)])
                    bb=np.array([b[0]+(b[1]-b[0])*(s-stations[0])/(stations[1]-stations[0]) for s in (lo,hi)])
                    delta=bb[:,:2]-aa[:,:2];lateral=tangent[0]*delta[:,1]-tangent[1]*delta[:,0]
                    if np.any(lateral*(1 if side=='left' else -1)<-1e-7):continue
                    reason=None
                    if np.max(np.linalg.norm(delta,axis=1))>width:reason='gap_exceeds_source_lane_width'
                    if np.max(np.abs(aa[:,2]-bb[:,2]))>.5:reason='source_height_layer_conflict'
                    d=original_b[1,:2]-original_b[0,:2];v=a[:,:2].mean(0)-original_b[0,:2]
                    inward='left' if d[0]*v[1]-d[1]*v[0]>0 else 'right'
                    driving=attribute(boundary.get(inward+'_driving_direction'),len(vertices),j)
                    if driving not in ('FORWARD','BACKWARD','BOTH','BIDIRECTIONAL'):reason='boundary_side_missing_or_not_drivable'
                    poly=Polygon(list(aa[:,:2])+list(bb[::-1,:2]))
                    if not poly.is_valid or poly.area<=1e-12:continue
                    if poly.intersection(lp).area>1e-7:reason='face_sweeps_existing_lane_interior'
                    if reason:
                        rejected.append(dict(lane_id=lid,boundary_id=bid,lane_segment=i,boundary_segment=j,reason=reason));continue
                    for kind in ('road_boundary','road_island'):
                        for other in sem.get(kind,[]):
                            if kind=='road_boundary' and str(other['id'])==str(bid):continue
                            pts=other.get('location',[])
                            if len(pts)<(2 if kind=='road_boundary' else 3) or any('z' not in p for p in pts):continue
                            xyz=np.array([[p['x'],p['y'],p['z']] for p in pts])
                            if np.min(np.abs(xyz[:,2,None]-aa[None,:,2]))>.5:continue
                            geometry=LineString(xyz[:,:2]) if kind=='road_boundary' else Polygon(xyz[:,:2])
                            if not geometry.is_valid:continue
                            if (poly.relate_pattern(geometry,'T********') if kind=='road_boundary' else poly.intersection(geometry).area>1e-10):
                                reason='original_'+kind+'_crosses_face';break
                        if reason:break
                    if reason:
                        rejected.append(dict(lane_id=lid,boundary_id=bid,lane_segment=i,boundary_segment=j,reason=reason));continue
                    accepted.append(dict(id='source_boundary_strip:'+str(lid)+':'+str(bid)+':'+str(i)+':'+str(j),
                        surface_kind='source_boundary_strip',left_edge=aa.tolist(),right_edge=bb.tolist(),
                        prev_lanes=[str(lid)],next_lanes=[str(lid)],source_lane_ids=[str(lid)],
                        source_boundary_id=str(bid),lane_side=side,driving_side=inward,driving_value=driving,
                        source_lane_segment=i,source_boundary_segment=j,local_arc_range_m=[float(lo),float(hi)],
                        source='ROAD_BOUNDARY_TO_LANE; source_xyz; common_arc_only'))
    return accepted,rejected


# Source-only cache: no trajectory/admission verdict is cached. Content hashes
# invalidate in-place geometry edits as well as different scene/layer subsets.
from collections import OrderedDict
import hashlib
import time
_STATIC_SURFACES = OrderedDict()
_SURFACE_UNIONS = OrderedDict()
ROAD_TIMINGS = dict(source_build_s=0., union_s=0., source_hits=0, union_hits=0)


def source_geometry_key(portable):
    value = dict(lanes=portable.get('lanes', []), physical_road=portable.get('physical_road', {}))
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _remember(cache, key, value, limit):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache)>limit: cache.popitem(last=False)
    return value


def _static_surface_parts(portable, key):
    if key in _STATIC_SURFACES:
        ROAD_TIMINGS['source_hits'] += 1
        _STATIC_SURFACES.move_to_end(key)
        return _STATIC_SURFACES[key]
    begun=time.perf_counter()
    polygons=[]
    for lane in portable['lanes']:
        if lane['left_edge'] is None or lane['right_edge'] is None: continue
        left,right=np.asarray(lane['left_edge']),np.asarray(lane['right_edge'])
        if len(left)<2 or len(right)<2: continue
        if np.square(left[[0,-1],:2]-right[[-1,0],:2]).sum()<np.square(left[[0,-1],:2]-right[[0,-1],:2]).sum():
            right=right[::-1]
        poly=Polygon(list(left[:,:2])+list(right[::-1,:2]))
        if poly.is_valid: polygons.append(poly)
    for face in source_lane_connectors(portable['lanes']):
        poly=Polygon([p[:2] for p in face['left_edge']]+[p[:2] for p in reversed(face['right_edge'])])
        polygons.append(poly)
    semantics=portable.get('physical_road',{})
    if semantics.get('available'):
        polygons.extend(adjacent_rail_seams(portable['lanes']))
        local_ids={str(x['id']) for x in portable['lanes']}
        for strip in semantics.get('supported_boundary_strips',[]):
            if not local_ids.intersection(strip['source_lane_ids']):continue
            poly=Polygon([p[:2] for p in strip['left_edge']]+[p[:2] for p in reversed(strip['right_edge'])])
            if poly.is_valid:polygons.append(poly)
    def xy(item):return [(p['x'],p['y']) for p in item['location']]
    for item in semantics.get('intersection_area',[]):
        poly=Polygon(xy(item))
        if poly.is_valid:polygons.append(poly)
    blocked=[]
    for item in semantics.get('road_island',[]):
        poly=Polygon(xy(item))
        if poly.is_valid:blocked.append((poly,poly))
    for item in semantics.get('road_boundary',[]):
        if item['category'] in ('tall_curb','obstacle_bars','guardrail','wall','fence'):
            line=LineString(xy(item));blocked.append((line,line.buffer(.02)))
    ROAD_TIMINGS['source_build_s']+=time.perf_counter()-begun
    return _remember(_STATIC_SURFACES,key,(polygons,blocked),32)


def road_surface(portable, vicinity):
    key=source_geometry_key(portable)
    polygons,blocked=_static_surface_parts(portable,key)
    selected=tuple(i for i,p in enumerate(polygons) if p.distance(vicinity)<25.)
    excluded=tuple(i for i,(query,p) in enumerate(blocked) if query.distance(vicinity)<25.)
    union_key=(key,selected,excluded)
    if union_key in _SURFACE_UNIONS:
        ROAD_TIMINGS['union_hits']+=1
        _SURFACE_UNIONS.move_to_end(union_key)
        return _SURFACE_UNIONS[union_key]
    begun=time.perf_counter()
    road=unary_union([polygons[i] for i in selected])
    semantics=portable.get('physical_road',{})
    # Existing construction policy unchanged. Caches do not add any geometry.
    if semantics.get('available'):road=road.buffer(.1,join_style=2).buffer(-.1,join_style=2)
    if excluded:road=road.difference(unary_union([blocked[i][1] for i in excluded]))
    pieces=list(road.geoms) if hasattr(road,'geoms') else [road]
    answer=([dict(exterior=list(p.exterior.coords),holes=[list(h.coords) for h in p.interiors])
             for p in pieces if p.geom_type=='Polygon'],semantics.get('available',False))
    ROAD_TIMINGS['union_s']+=time.perf_counter()-begun
    return _remember(_SURFACE_UNIONS,union_key,answer,256)
