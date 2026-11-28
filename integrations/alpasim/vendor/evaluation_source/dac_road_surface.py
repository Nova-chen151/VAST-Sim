"""Topology-backed NuRec road surfaces; lane membership is a separate layer.

No dilation, snapping, convex hull or unassociated endpoint connection is used.
Lane seams require explicit lateral, consecutive or sibling associations and
verified original rail support. Physical road boundaries and islands constrain
every inferred face; lane membership remains separate from the DAC surface.
"""
from __future__ import annotations
import argparse, gzip, hashlib, io, json, math, zipfile
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon, LineString, Point, mapping, shape
from shapely.ops import unary_union, polygonize_full, substring
from shapely.strtree import STRtree
from shapely.errors import GEOSException

MAP_SCHEMA = 'nurec_topological_road_surface_v3_local_20261024'
POLICY = dict(buffer_m=0.0, endpoint_snap_m=0.0, convex_hull=False,
              adjacent_seams='explicit lateral association; original curved facing rails; local-side and monotonic arc correspondence; no boundary crossing',
              longitudinal_seams='explicit unique NEXT/PREVIOUS topology; actual end cross-sections; shared raw boundary/laneline evidence; no boundary crossing',
              branch_merge_seams='explicit sibling topology and common predecessor/successor; one VIRTUAL facing rail and only VIRTUAL/dashed peer; width checked on uncovered residual faces; no physical boundary crossing',
              opposite_seams='reciprocal opposite-lane association; same original dashed divider with both sides drivable; original facing rails and existing lane-width bound; no physical boundary crossing',
              local_lane_fallback='same scene, metre units, exact lane ID and raw world-rail agreement; otherwise reject',
              closed_faces='exact original boundary network polygonization; known lane interior and directed-side support',
              islands='subtract valid raw road_island polygons from every DAC surface',
              unsupported='preserve valid lane/intersection representation; record reason')

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def points(v): return [[float(p['x']),float(p['y'])] for p in v or []]
def parts(g):
    if g.is_empty:return []
    if g.geom_type=='Polygon':return [g]
    if g.geom_type in ('MultiPolygon','GeometryCollection'):return [p for a in g.geoms for p in parts(a)]
    return []
def record(g,kind,ident,typ=None,**kw):
    return dict(id=str(ident),kind=kind,type=typ,geometry=mapping(g),**kw)
def geom(r):return shape(r['geometry'])
def valid_polygon(x):
    if len(x)<3:return None
    p=Polygon(x)
    return p if p.is_valid and not p.is_empty and p.area>0 else None


def exact_surface_union(polygons):
    """Union without buffering, coordinate snapping or a precision grid.

    Cascaded overlay can fail on valid near-coincident source rails. The
    deterministic binary overlay retries only the operation order, preserving
    every input polygon and recording the method; it never drops a polygon.
    """
    try:
        return unary_union(polygons), 'GEOS_cascaded_union'
    except GEOSException:
        remaining=sorted(polygons,key=lambda p:(-p.area,p.wkb_hex))
        while len(remaining)>1:
            remaining=[remaining[i].union(remaining[i+1]) if i+1<len(remaining) else remaining[i]
                       for i in range(0,len(remaining),2)]
        return remaining[0] if remaining else Polygon(), 'GEOS_deterministic_pairwise_union_no_coordinate_changes'

def read_tables(usdz):
    import pyarrow.parquet as pq
    names=['lane','road_boundary','road_island','intersection_area','association','lane_line','drivable_area','road_area']
    data={};sources={};errors={}
    with zipfile.ZipFile(usdz) as z:
        for n in names:
            name=f'clipgt/{n}.parquet'
            if name not in z.namelist():data[n]=[];errors[n]='table absent';continue
            raw=z.read(name);sources[n]={'source':str(usdz)+'!'+name,'sha256':hashlib.sha256(raw).hexdigest()}
            try:data[n]=pq.read_table(io.BytesIO(raw)).to_pylist()
            except Exception as e:data[n]=[];errors[n]=f'{type(e).__name__}: {e}'
    return data,sources,errors

def lateral_seam(a,b,kind):
    """Cross-sections between associated facing rails, on their common support."""
    axis=(np.asarray(a['left'][-1])+a['right'][-1]-np.asarray(a['left'][0])-a['right'][0])/2
    norm=np.linalg.norm(axis)
    if norm<1e-8:return None,'degenerate lane direction'
    axis/=norm;origin=np.asarray(a['left'][0]);normal=np.array([-axis[1],axis[0]])
    rail_a=np.asarray(a['left'] if kind=='LEFT_LANE' else a['right'])
    # Select the facing side by actual source geometry, never ID order.
    rail_b=min([np.asarray(b['left']),np.asarray(b['right'])],key=lambda r:LineString(rail_a).distance(LineString(r)))
    def stations(rail):
        s=(rail-origin)@axis
        if s[-1]<s[0]:rail=rail[::-1];s=s[::-1]
        if np.any(np.diff(s)<=1e-8):return None,None
        return s,rail
    sa,ra=stations(rail_a);sb,rb=stations(rail_b)
    if sa is None or sb is None:return None,'nonmonotonic facing rails; no cross-section inference'
    lo=max(sa[0],sb[0]);hi=min(sa[-1],sb[-1])
    if hi-lo<=1e-8:return None,'no common longitudinal support'
    st=np.unique(np.r_[lo,sa[(sa>lo)&(sa<hi)],sb[(sb>lo)&(sb<hi)],hi])
    xa=np.column_stack([np.interp(st,sa,ra[:,k]) for k in [0,1]])
    xb=np.column_stack([np.interp(st,sb,rb[:,k]) for k in [0,1]])
    direction=1 if kind=='LEFT_LANE' else -1
    if np.any(((xb-xa)@normal)*direction < -1e-6):return None,'association facing-side contradiction'
    p=valid_polygon([*xa,*xb[::-1]])
    if p is None:return None,'degenerate or self-intersecting seam'
    # A seam cannot cover the interior of either adjacent lane.
    if p.intersection(a['poly']).area>1e-6 or p.intersection(b['poly']).area>1e-6:return None,'seam overlaps lane interior'
    wa=a['poly'].area/max(LineString(a['left']).length,1e-8);wb=b['poly'].area/max(LineString(b['left']).length,1e-8)
    if np.max(np.linalg.norm(xa-xb,axis=1))>min(wa,wb):return None,'association gap exceeds a lane width; ambiguous road topology'
    return p,None


def association_pairs(rows, kind):
    pairs = set()
    for row in rows:
        if row.get('key', {}).get('kind') != kind:
            continue
        value = row.get('association') or {}
        subjects, objects = value.get('subjects') or [], value.get('objects') or []
        subjects = [subjects] if isinstance(subjects, str) else subjects
        objects = [objects] if isinstance(objects, str) else objects
        pairs.update((str(a), str(b)) for a in subjects for b in objects if a != b and str(b) != '-1')
    return pairs


def _rail_coordinates(xy):
    a = np.asarray(xy, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) < 2 or not np.isfinite(a).all():
        return None
    keep = np.r_[True, np.linalg.norm(np.diff(a, axis=0), axis=1) > 0]
    a = a[keep]
    return a if len(a) >= 2 else None


def _unit(vector):
    length = np.linalg.norm(vector)
    return vector / length if length > 1e-12 else None


def curved_lateral_seam(a, b, kind, *, sibling_crossing=False):
    """Keep source rail vertices and test correspondence in local arc coordinates.

    The original rails, rather than a global straight projection or a hull,
    bound the new face. End caps join only their common longitudinal support.
    """
    ra = _rail_coordinates(a['left'] if kind == 'LEFT_LANE' else a['right'])
    if ra is None:
        return None, 'incomplete facing rail', None
    la = LineString(ra)
    side_b = min(('left', 'right'), key=lambda side: la.distance(LineString(b[side])))
    rb = _rail_coordinates(b[side_b])
    if rb is None:
        return None, 'incomplete associated facing rail', None
    if np.linalg.norm(ra[0]-rb[-1])+np.linalg.norm(ra[-1]-rb[0]) < np.linalg.norm(ra[0]-rb[0])+np.linalg.norm(ra[-1]-rb[-1]):
        rb = rb[::-1]
    lb = LineString(rb)
    a_stations = np.array([la.project(Point(x)) for x in rb])
    b_stations = np.array([lb.project(Point(x)) for x in ra])
    if np.any(np.diff(a_stations) < -1e-8) or np.any(np.diff(b_stations) < -1e-8):
        return None, 'nonmonotonic local facing-rail correspondence', None
    aa = substring(la, a_stations[0], a_stations[-1])
    bb = substring(lb, b_stations[0], b_stations[-1])
    if aa.geom_type != 'LineString' or bb.geom_type != 'LineString':
        return None, 'no common curved longitudinal support', None
    xa, xb = np.asarray(aa.coords), np.asarray(bb.coords)
    p = valid_polygon([*xa, *xb[::-1]])
    if sibling_crossing:
        ring = [*xa, *xb[::-1], xa[0]]
        faces, _, _, _ = polygonize_full(unary_union([LineString([x,y]) for x,y in zip(ring[:-1],ring[1:]) if np.linalg.norm(x-y)>0]))
        p = unary_union(parts(faces)).difference(unary_union([a['poly'],b['poly']]))
    if p is None or p.is_empty:
        return None, 'degenerate or crossing curved rails', None
    # Compare the actual facing rail to the local tangent, including turns.
    direction = 1 if kind == 'LEFT_LANE' else -1
    max_gap = 0.0
    for i, q in enumerate(xa):
        tangent = _unit(xa[min(i+1,len(xa)-1)]-xa[max(i-1,0)])
        if tangent is None:
            return None, 'degenerate local rail tangent', None
        other = np.asarray(bb.interpolate(bb.project(Point(q))).coords[0])
        delta = other-q
        if not sibling_crossing and (tangent[0]*delta[1]-tangent[1]*delta[0])*direction < -1e-6:
            return None, 'local facing-side contradiction', None
        max_gap = max(max_gap, float(np.linalg.norm(delta)))
    max_gap = max(max_gap, max(aa.distance(Point(q)) for q in xb))
    width_validation = 'whole_facing_rail_support'
    if sibling_crossing:
        # Sibling rails may cross through already covered lane interiors
        # before separating. Those removed regions are not new road faces.
        # Validate only the exact uncovered faces against the SAME lane-width
        # bound. Polygonization retains original rail vertices/intersections;
        # the sum of distances to both original rails measures local width at
        # each residual vertex, including difference-created clipping vertices.
        residual_vertices = [q for poly in parts(p)
                             for ring in [poly.exterior,*poly.interiors]
                             for q in ring.coords]
        max_gap = max(aa.distance(Point(q))+bb.distance(Point(q))
                      for q in residual_vertices)
        width_validation = 'uncovered_residual_face_against_original_facing_rails'
    widths = [v['poly'].area/max(LineString(v['left']).length,1e-8) for v in (a,b)]
    if max_gap > min(widths):
        return None, 'facing rail gap exceeds a lane width; topology remains ambiguous', None
    if p.intersection(a['poly']).area > 1e-6 or p.intersection(b['poly']).area > 1e-6:
        return None, 'curved seam overlaps lane interior', None
    return p, None, {'method':'original_rail_arc_correspondence', 'facing_sides':['left' if kind=='LEFT_LANE' else 'right',side_b], 'max_facing_gap_m':max_gap, 'width_validation':width_validation, 'lane_width_limit_m':min(widths), 'original_endpoints':[xa[0].tolist(),xa[-1].tolist(),xb[0].tolist(),xb[-1].tolist()]}


def longitudinal_seam(a, b, boundary_evidence):
    """A small missing face between explicitly consecutive source cross-sections.

    No endpoint is moved. Exact original end caps and the associated left/right
    rail continuations bound the face. Split/merge ambiguity is checked by the
    caller; the shared original line/boundary is additional topology evidence.
    """
    if not boundary_evidence:
        return None, 'no shared raw boundary or laneline support', None
    al, ar, bl, br = [np.asarray(x, dtype=float) for x in (a['left'],a['right'],b['left'],b['right'])]
    ta, tb = _unit((al[-1]-al[-2])+(ar[-1]-ar[-2])), _unit((bl[1]-bl[0])+(br[1]-br[0]))
    if ta is None or tb is None or float(ta@tb) <= 0.5:
        return None, 'consecutive cross-section tangent is ambiguous', None
    wa, wb = al[-1]-ar[-1], bl[0]-br[0]
    if _unit(wa) is None or _unit(wb) is None or float(_unit(wa)@_unit(wb)) <= 0.5:
        return None, 'consecutive cross-section sides disagree', None
    deltas = [bl[0]-al[-1],br[0]-ar[-1]]
    gap = max(float(np.linalg.norm(d)) for d in deltas)
    if gap > min(np.linalg.norm(wa),np.linalg.norm(wb)):
        return None, 'consecutive gap exceeds source cross-section width', None
    if min(float(d@ta) for d in deltas) < -min(np.linalg.norm(wa),np.linalg.norm(wb))/4:
        return None, 'consecutive endpoint points behind previous section', None
    # End caps sometimes intersect because the independently sampled raw rails
    # overlap on one side. Polygonize that exact four-edge network, without
    # buffer(0), so any missing triangle remains bounded by the source edges.
    ring = [al[-1],bl[0],br[0],ar[-1],al[-1]]
    faces, _, _, _ = polygonize_full(unary_union([LineString([x,y]) for x,y in zip(ring[:-1],ring[1:]) if np.linalg.norm(x-y)>0]))
    p = unary_union(parts(faces)).difference(unary_union([a['poly'],b['poly']]))
    if p.is_empty or p.area <= 1e-12:
        return None, 'consecutive cross-sections already covered', None
    return p, None, {'method':'exact_associated_end_cross_sections','end_cross_sections':[al[-1].tolist(),ar[-1].tolist(),bl[0].tolist(),br[0].tolist()],'max_endpoint_gap_m':gap,'tangent_cosine':float(ta@tb),'shared_raw_support':boundary_evidence}


def _boundary_crosses_interior(p, boundary_union):
    # A boundary lying exactly on a face edge is not an interior crossing.
    return boundary_union is not None and p.relate_pattern(boundary_union, 'T********')


def opposite_lane_seam(a, b, side, shared_markings):
    """Recover an omitted divider strip, not an unlabelled median or shoulder.

    The caller requires reciprocal opposite-lane associations. Both facing
    rails must reference the same physical dashed marking, whose two sides
    permit traffic. Original rail vertices bound the face; the existing seam
    width and physical-boundary checks remain in force.
    """
    permitted = {'LONG_DASHED_SINGLE', 'SHORT_DASHED_SINGLE', 'DASHED_SINGLE'}
    styles = [v['raw'].get(side+'_edge_styles') or [] for v in (a,b)]
    if any(not v or not set(v) <= permitted for v in styles):
        return None, 'opposite facing rails are not both explicitly dashed', None
    directions = [_unit((np.asarray(v['left'][-1])-v['left'][0])+(np.asarray(v['right'][-1])-v['right'][0])) for v in (a,b)]
    if any(v is None for v in directions) or float(directions[0]@directions[1]) >= -0.5:
        return None, 'opposite source directions are inconsistent', None
    facing = LineString(a[side])
    if min(('left','right'), key=lambda k:facing.distance(LineString(b[k]))) != side:
        return None, 'opposite association disagrees with actual facing side', None
    valid = {}
    drivable = {'FORWARD','BACKWARD','BOTH','BIDIRECTIONAL'}
    for ident, raw in shared_markings.items():
        mark_styles = raw.get('styles') or []
        left, right = raw.get('left_driving_direction') or [], raw.get('right_driving_direction') or []
        xyz = raw.get('line_rail') or []
        if (mark_styles and set(mark_styles)<=permitted and left and right and
                set(left)<=drivable and set(right)<=drivable and len(xyz)>=2 and
                all(all(k in q and np.isfinite(q[k]) for k in ('x','y','z')) for q in xyz)):
            valid[ident] = raw
    if not valid:
        return None, 'no shared original dashed marking with two drivable sides', None
    kind = 'LEFT_LANE' if side=='left' else 'RIGHT_LANE'
    p, error = lateral_seam(a,b,kind)
    evidence = {'method':'shared_global_station_original_rails'}
    if p is None:
        p,error,evidence = curved_lateral_seam(a,b,kind)
    if p is None:
        return None,error,None
    marker_union = unary_union([LineString(points(v['line_rail'])) for v in valid.values()])
    if any(piece.intersection(marker_union).length <= 1e-8 for piece in parts(p)):
        return None, 'shared marking does not traverse each inferred divider face', None
    evidence.update(shared_original_marking_ids=sorted(valid), facing_sides=[side,side],
                    facing_edge_styles=[sorted(set(v)) for v in styles],
                    original_marking_overlap_m=p.intersection(marker_union).length,
                    opposite_direction_cosine=float(directions[0]@directions[1]))
    return p,None,evidence


def _portable_local_lanes(task, raw, lookup, lanes, sources, rejected):
    """Recover only missing IDs whose world-frame rails are independently known."""
    missing = set(raw)-set(lookup)
    if not missing:
        return
    candidates = [task.get('map_portable_path'),str(Path(task['run_dir'])/'metric_inputs/map_portable.json.gz'),str(Path(task['scene_dir'])/'map_portable.json.gz')]
    for candidate in dict.fromkeys(c for c in candidates if c):
        if not Path(candidate).is_file():
            continue
        with gzip.open(candidate,'rt') as f:
            blob = json.load(f)
        if str(blob.get('map_id')) != 'alpasim_usdz:clipgt-'+task['scene_uuid'] or blob.get('units') not in ('m','meters','metres','world_metres'):
            rejected.append({'kind':'portable_lane_fallback','source':candidate,'reason':'scene ID or metre coordinate units not verified'})
            continue
        portable = {str(v.get('id')):v for v in blob.get('lanes',[])}
        for ident in sorted(missing):
            v = portable.get(ident)
            if v is None:
                continue
            left, right = [x[:2] for x in v.get('left_edge',[])], [x[:2] for x in v.get('right_edge',[])]
            poly = valid_polygon(left+right[::-1]) if left and right else None
            source = raw[ident]
            # At least two known raw vertices on each side are required. A
            # matching map ID alone cannot certify the coordinate frame.
            agreement = []
            for side, recovered in (('left_rail',left),('right_rail',right)):
                original = points(source.get(side))
                if len(original)<2 or len(recovered)<2:
                    agreement.append(False);continue
                line=LineString(recovered)
                agreement.append(max(line.distance(Point(q)) for q in original)<=1e-7)
            if poly is None or not all(agreement):
                rejected.append({'kind':'portable_lane_fallback','id':ident,'source':candidate,'reason':'raw world rails do not independently verify recovered geometry'})
                continue
            lookup[ident]={'left':left,'right':right,'poly':poly,'raw':source}
            lanes.append(record(poly,'lane',ident,v.get('type'),fallback_source=candidate,coordinate_verification='same scene and ID; both raw rails agree within 1e-7m; no coordinate transform'))
            sources.setdefault('portable_fallback',[]).append({'source':candidate,'sha256':digest(candidate),'lane_id':ident})
            missing.remove(ident)
        if not missing:
            break
    for ident in sorted(missing):
        rejected.append({'kind':'portable_lane_fallback','id':ident,'reason':'no independently verified local representation; preserve missing lane'})


DRIVABLE_SIDES = {'FORWARD', 'BACKWARD', 'BOTH', 'BIDIRECTIONAL'}
PASSABLE_STYLES = {'VIRTUAL', 'LONG_DASHED_SINGLE', 'SHORT_DASHED_SINGLE', 'DASHED_SINGLE'}


def segment_attribute(values, vertex_count, index):
    """Never extend a short array or infer a transition between unequal endpoints."""
    values = values or []
    if len(values) == 1:
        return values[0], None
    if len(values) == vertex_count - 1:
        return values[index], None
    if len(values) == vertex_count:
        if values[index] == values[index+1]:
            return values[index], None
        return None, 'attribute_transition_without_exact_breakpoint'
    return None, 'missing_or_unaligned_segment_attribute'


def rail_segments(raw, field, attribute=None):
    vertices = raw.get(field) or []
    for i, (p, q) in enumerate(zip(vertices[:-1], vertices[1:])):
        if not all(all(k in v and math.isfinite(v[k]) for k in ('x','y','z')) for v in (p,q)):
            yield i, None, None, 'missing_finite_world_xyz'
            continue
        xyz = np.array([[v[k] for k in ('x','y','z')] for v in (p,q)])
        value, error = segment_attribute(raw.get(attribute), len(vertices), i) if attribute else (None,None)
        yield i, xyz, value, error


def segment_strip(a, b, side, width_limit):
    """Exact rails restricted to shared local arc support, without extrapolation.

    The 0.5m height discrepancy is an inference rejection guard, not a DAC
    tolerance. Source topology remains mandatory even for coplanar segments.
    """
    av, bv = a[1,:2]-a[0,:2], b[1,:2]-b[0,:2]
    length, blength = np.linalg.norm(av), np.linalg.norm(bv)
    if min(length,blength) <= 1e-8:
        return None, 'degenerate_source_segment', None
    tangent = av/length
    if abs(float(tangent @ (bv/blength))) <= 0.5:
        return None, 'local_tangent_conflict', None
    bs = (b[:,:2]-a[0,:2]) @ tangent
    if bs[1] < bs[0]:
        b, bs = b[::-1], bs[::-1]
    lo, hi = max(0.,bs[0]), min(length,bs[1])
    if hi-lo <= 1e-8:
        return None, 'no_common_local_arc_support', None
    aa = np.array([a[0]+(a[1]-a[0])*s/length for s in (lo,hi)])
    bb = np.array([b[0]+(b[1]-b[0])*(s-bs[0])/(bs[1]-bs[0]) for s in (lo,hi)])
    delta = bb[:,:2]-aa[:,:2]
    lateral = tangent[0]*delta[:,1]-tangent[1]*delta[:,0]
    if np.any(lateral * (1 if side=='left' else -1) < -1e-7):
        return None, 'local_road_side_conflict', None
    gap = float(np.max(np.linalg.norm(delta,axis=1)))
    if gap > width_limit:
        return None, 'local_gap_exceeds_source_lane_width', None
    z_gap = float(np.max(np.abs(aa[:,2]-bb[:,2])))
    if z_gap > 0.5:
        return None, 'source_height_layers_incompatible', None
    p = valid_polygon([*aa[:,:2],*bb[::-1,:2]])
    if p is None:
        return None, 'zero_or_invalid_local_strip', None
    return p, None, dict(local_arc_range_m=[float(lo),float(hi)],max_gap_m=gap,
                         max_height_gap_m=z_gap,source_support_xyz=[aa.tolist(),bb.tolist()])


def segmented_surfaces(data, lookup, boundaries, boundary_union, rejected):
    """Local faces require explicit topology plus segment-specific evidence."""
    faces=[]
    assoc=data['association']
    raw_bounds={str(r['key']['map_id']):r['road_boundary'] for r in data['road_boundary']}
    markings={str(r['key']['map_id']):r['lane_line'] for r in data['lane_line']}
    line_ids={}
    for side in ('left','right'):
        for a,b in association_pairs(assoc,'LANE_TO_'+side.upper()+'_BOUNDARY_LANELINE'):
            line_ids.setdefault((a,side),set()).add(b)
    next_pairs=association_pairs(assoc,'NEXT_LANE') | {(b,a) for a,b in association_pairs(assoc,'PREVIOUS_LANE')}

    def reject(kind, ids, reason, **extra):
        rejected.append(dict(kind=kind,id=':'.join(ids),lane_ids=[i for i in ids if i in lookup],reason=reason,**extra))

    def accept(poly, kind, ids, evidence):
        if _boundary_crosses_interior(poly,boundary_union):
            reject(kind,ids,'physical_boundary_crosses_local_face',evidence=evidence)
            return
        # Overlap with an existing lane is harmless in the final union.
        # Subtracting and then re-unioning nearly coincident source rails
        # creates numerical slivers and can invalidate otherwise valid faces.
        # Keep the original rail-bounded polygon without this redundant cut.
        for part in parts(poly):
            if part.area>1e-12:
                faces.append(record(part,kind,':'.join(ids)+':'+str(len(faces)),
                                    'source_segment_supported',lane_ids=[i for i in ids if i in lookup],evidence=evidence))

    # Open/clipped curbs can bound a face over the supported local interval.
    for bid,lid in sorted(association_pairs(assoc,'ROAD_BOUNDARY_TO_LANE')):
        if bid not in raw_bounds or lid not in lookup:
            reject('outer_boundary_strip',[lid,bid],'associated_source_geometry_missing')
            continue
        lane, boundary=lookup[lid],raw_bounds[bid]
        width=lane['poly'].area/max(LineString(lane['left']).length,1e-8)
        for side in ('left','right'):
            for i,a,style,error in rail_segments(lane['raw'],side+'_rail'):
                if error:
                    reject('outer_boundary_strip',[lid,bid],error,lane_side=side,lane_segment=i);continue
                for j,b,_,berror in rail_segments(boundary,'location'):
                    if berror:
                        reject('outer_boundary_strip',[lid,bid],berror,boundary_segment=j);continue
                    p,error,evidence=segment_strip(a,b,side,width)
                    if p is None:
                        if error not in ('no_common_local_arc_support','zero_or_invalid_local_strip','local_road_side_conflict'):
                            reject('outer_boundary_strip',[lid,bid],error,lane_side=side,lane_segment=i,boundary_segment=j)
                        continue
                    # Lane lies on the permitted side of the ORIGINAL directed boundary.
                    d=b[1,:2]-b[0,:2];v=a[:,:2].mean(axis=0)-b[0,:2]
                    inward='left' if d[0]*v[1]-d[1]*v[0]>0 else 'right'
                    val,attr_error=segment_attribute(boundary.get(inward+'_driving_direction'),len(boundary['location']),j)
                    if attr_error or val not in DRIVABLE_SIDES:
                        reject('outer_boundary_strip',[lid,bid],attr_error or 'boundary_inward_side_not_drivable',
                               lane_side=side,lane_segment=i,boundary_segment=j,field=inward+'_driving_direction',value=val)
                        continue
                    # A rail on the far side would sweep across its own lane.
                    if p.intersection(lane['poly']).area>1e-7:
                        reject('outer_boundary_strip',[lid,bid],'not_outward_of_associated_lane',lane_side=side,lane_segment=i,boundary_segment=j);continue
                    evidence.update(boundary_id=bid,lane_side=side,lane_segment=i,boundary_segment=j,
                                    driving_side=inward,driving_value=val,association='ROAD_BOUNDARY_TO_LANE')
                    accept(p,'outer_boundary_strip',[lid,bid],evidence)

    seen=set()
    for kind in ('LEFT_LANE','RIGHT_LANE','LEFT_OPPOSITE_LANE','RIGHT_OPPOSITE_LANE','BRANCH_SIBLING_LANE','MERGE_SIBLING_LANE'):
        pairs=association_pairs(assoc,kind)
        for ai,bi in sorted(pairs):
            key=(kind,tuple(sorted((ai,bi))))
            if key in seen or ai not in lookup or bi not in lookup:continue
            seen.add(key);a,b=lookup[ai],lookup[bi]
            opposite='OPPOSITE' in kind;sibling='SIBLING' in kind
            if opposite and (bi,ai) not in pairs:
                reject('local_topology_strip',[ai,bi],'opposite_association_not_reciprocal',association=kind);continue
            common=[]
            if sibling:
                common=sorted(({x for x,y in next_pairs if y==ai}&{x for x,y in next_pairs if y==bi}) if kind.startswith('BRANCH') else ({y for x,y in next_pairs if x==ai}&{y for x,y in next_pairs if x==bi}))
                if not common:
                    reject('local_topology_strip',[ai,bi],'sibling_missing_common_topological_lane',association=kind);continue
                sa,sb=min(((x,y) for x in ('left','right') for y in ('left','right')),key=lambda xy:LineString(a[xy[0]]).distance(LineString(b[xy[1]])))
            else:
                sa='left' if kind.startswith('LEFT') else 'right'
                sb=sa if opposite else ('right' if sa=='left' else 'left')
            shared=line_ids.get((ai,sa),set())&line_ids.get((bi,sb),set())
            if opposite and not shared:
                reject('local_topology_strip',[ai,bi],'missing_shared_original_divider_id',association=kind);continue
            width=min(v['poly'].area/max(LineString(v['left']).length,1e-8) for v in (a,b))
            for i,aa,stylea,err_a in rail_segments(a['raw'],sa+'_rail',sa+'_edge_styles'):
                if aa is None:continue
                for j,bb,styleb,err_b in rail_segments(b['raw'],sb+'_rail',sb+'_edge_styles'):
                    if bb is None:continue
                    p,error,evidence=segment_strip(aa,bb,sa,width)
                    if p is None:continue
                    if (sibling or opposite) and (err_a or err_b or stylea not in PASSABLE_STYLES or styleb not in PASSABLE_STYLES or (sibling and 'VIRTUAL' not in (stylea,styleb)) or (opposite and 'VIRTUAL' in (stylea,styleb))):
                        reject('local_topology_strip',[ai,bi],err_a or err_b or 'segment_edge_style_not_passable',association=kind,segments=[i,j],facing_sides=[sa,sb],styles=[stylea,styleb]);continue
                    support=[]
                    if opposite:
                        for mid in sorted(shared):
                            m=markings.get(mid,{})
                            for k,mm,ms,me in rail_segments(m,'line_rail','styles'):
                                if mm is None or me or ms not in PASSABLE_STYLES-{'VIRTUAL'}:continue
                                lv,le=segment_attribute(m.get('left_driving_direction'),len(m['line_rail']),k)
                                rv,re=segment_attribute(m.get('right_driving_direction'),len(m['line_rail']),k)
                                if le or re or lv not in DRIVABLE_SIDES or rv not in DRIVABLE_SIDES:continue
                                # Restrict the proposed face to the marking's own
                                # support; partial traversal is not authority for
                                # the remainder of a long candidate face.
                                line=LineString(mm[:,:2])
                                if line.intersection(p).length<=1e-8:continue
                                direction=_unit(aa[1,:2]-aa[0,:2]);stations=(mm[:,:2]-aa[0,:2])@direction
                                length=float(np.linalg.norm(aa[1,:2]-aa[0,:2]))
                                lo,hi=max(0.,min(stations)),min(length,max(stations))
                                if hi-lo<=1e-8:continue
                                clipped=np.array([aa[0]+(aa[1]-aa[0])*t/length for t in (lo,hi)])
                                pp,_,ev=segment_strip(clipped,bb,sa,width)
                                mark_guard,_,_=segment_strip(clipped,mm,sa,width)
                                if pp is not None and mark_guard is not None and line.intersection(pp).length>1e-8:
                                    support.append({'id':mid,'segment':k})
                                    ev.update(association=kind,segments=[i,j],facing_sides=[sa,sb],styles=[stylea,styleb],marking_segments=[support[-1]],common_lane_ids=common)
                                    accept(pp,'local_topology_strip',[ai,bi],ev)
                        if not support:
                            reject('local_topology_strip',[ai,bi],'no_local_dashed_drivable_divider_support',association=kind,segments=[i,j],facing_sides=[sa,sb])
                        continue
                    evidence.update(association=kind,segments=[i,j],facing_sides=[sa,sb],styles=[stylea,styleb],marking_segments=support,common_lane_ids=common)
                    accept(p,'local_topology_strip',[ai,bi],evidence)
    return faces


def lane_height_agreement(a,b):
    """Reject inferred connections without comparable original 3D rail support."""
    rails=[]
    for lane in (a,b):
        raw=lane['raw'];xyz=[]
        for side in ('left','right'):
            rr=raw.get(side+'_rail') or []
            if len(rr)<2 or not all(all(k in q and math.isfinite(q[k]) for k in ('x','y','z')) for q in rr):
                return False,'missing_original_rail_height'
            xyz.append(np.array([[q[k] for k in ('x','y','z')] for q in rr]))
        rails.append(xyz)
    # Compare only nearest facing vertices, not absolute height range over a slope.
    distances=[]
    for v in rails[0]:
        for q in v:
            candidates=[]
            for other in rails[1]:
                for x,y in zip(other[:-1],other[1:]):
                    d=y[:2]-x[:2];den=float(d@d)
                    if den<=1e-12:continue
                    t=float(np.clip((q[:2]-x[:2])@d/den,0,1));p=x+t*(y-x)
                    candidates.append((float(np.linalg.norm(q[:2]-p[:2])),abs(float(q[2]-p[2]))))
            if candidates:distances.append(min(candidates)[1])
    return (bool(distances) and min(distances)<=0.5), 'source_height_layers_incompatible'


def face_height_agreement(face,a,b):
    def nearest_z(lane,xy):
        candidates=[]
        for side in ('left','right'):
            for _,seg,_,err in rail_segments(lane['raw'],side+'_rail'):
                if seg is None:continue
                d=seg[1,:2]-seg[0,:2];den=float(d@d)
                if den<=1e-12:continue
                t=float(np.clip((xy-seg[0,:2])@d/den,0,1));q=seg[0]+t*(seg[1]-seg[0])
                candidates.append((float(np.linalg.norm(xy-q[:2])),float(q[2])))
        return min(candidates)[1] if candidates else None
    for poly in parts(face):
        for xy in poly.exterior.coords:
            za,zb=nearest_z(a,np.asarray(xy)),nearest_z(b,np.asarray(xy))
            if za is None or zb is None or abs(za-zb)>0.5:return False
    return True

def build_map(task):
    data,sources,errors=read_tables(task['usdz_path']);rejected=[];lanes=[];lookup={};intersections=[];islands=[];boundaries=[];surfaces=[]
    raw_lanes={str(r.get('key',{}).get('map_id')):(r.get('lane') or {}) for r in data['lane'] if r.get('key',{}).get('map_id') is not None}
    for r in data['lane']:
        v=r.get('lane') or {};ident=(r.get('key') or {}).get('map_id');left=points(v.get('left_rail'));right=points(v.get('right_rail'))
        p=valid_polygon(left+right[::-1]) if left and right else None
        if p is None:
            if ident is not None:rejected.append({'kind':'lane','id':ident,'reason':'invalid/incomplete raw rails'})
            continue
        meta={'vehicle_types':v.get('vehicle_types'),'use_types':v.get('use_types'),'lane_direction':v.get('lane_direction')}
        lanes.append(record(p,'lane',ident,v.get('lane_direction'),**meta));lookup[str(ident)]={'left':left,'right':right,'poly':p,'raw':v}
    _portable_local_lanes(task,raw_lanes,lookup,lanes,sources,rejected)
    for n,store in [('intersection_area',intersections),('road_island',islands)]:
        for r in data[n]:
            v=r.get(n) or {};ident=(r.get('key') or {}).get('map_id');xy=points(v.get('location'));p=valid_polygon(xy)
            if p is not None:store.append(record(p,n,ident,v.get('category'),is_complete=v.get('is_complete')))
            elif ident is not None:rejected.append({'kind':n,'id':ident,'reason':'invalid polygon; not repaired or expanded'})
    for r in data['road_boundary']:
        v=r.get('road_boundary') or {};xy=points(v.get('location'));ident=(r.get('key') or {}).get('map_id')
        if len(xy)<2:continue
        boundaries.append(dict(id=str(ident),type=v.get('category'),xy=xy,xyz=v.get('location'),left=v.get('left_driving_direction'),right=v.get('right_driving_direction'),first_end=v.get('is_first_point_physical_end'),last_end=v.get('is_last_point_physical_end')))
    for n in ['drivable_area','road_area']:
        for r in data[n]:
            v=r.get(n) or {};p=valid_polygon(points(v.get('location')))
            # Only an explicitly drivable type; generic road area is not automatically safe.
            category=str(v.get('category','')).lower()
            if p is not None and (n=='drivable_area' or category in ['drivable','drivable_area','driving']):surfaces.append(record(p,'explicit_drivable',r.get('key',{}).get('map_id'),category))
    segments=[LineString(x['xy']) for x in boundaries];boundary_union=unary_union(segments) if segments else None
    seed=unary_union([geom(x) for x in lanes+intersections])
    closed_count=0
    if segments:
        faces,cuts,dangles,invalid=polygonize_full(unary_union(segments))
        source_vertices = {tuple(x) for b in boundaries for x in b['xy']}
        for i,p in enumerate(parts(faces)):
            if any(tuple(v) not in source_vertices for v in p.exterior.coords):
                rejected.append({'kind':'closed_boundary_face','id':i,'reason':'planar intersection node lacks explicit source boundary vertex'});continue
            if p.intersection(seed).area<=1e-6:
                rejected.append({'kind':'closed_boundary_face','id':i,'reason':'no lane/intersection interior support'});continue
            # The face needs declared drivable inward sides, not merely geometric closure.
            evidence=0;contradiction=False
            for b in boundaries:
                xy=np.asarray(b['xy']);left=b['left'] or [];right=b['right'] or []
                for j,(a,z) in enumerate(zip(xy[:-1],xy[1:])):
                    seg=LineString([a,z]);length=seg.length
                    if length<=1e-8 or p.boundary.intersection(seg).length<length*.99:continue
                    mid=(a+z)/2;direction=(z-a)/length;normal=np.array([-direction[1],direction[0]])
                    # tiny probe determines boundary side only; no map geometry is altered.
                    inward=1 if p.contains(Point(*(mid+normal*1e-7))) else -1
                    side=left if inward==1 else right;value,attribute_error=segment_attribute(side,len(xy),j)
                    if attribute_error:contradiction=True
                    if value=='NOT_DRIVABLE':contradiction=True
                    elif value in ['FORWARD','BACKWARD','BOTH','BIDIRECTIONAL']:evidence+=1
            if evidence and not contradiction:
                surfaces.append(record(p,'closed_road_boundary',f'face:{i}','drivable',boundary_ids=[b['id'] for b in boundaries if p.boundary.intersection(LineString(b['xy'])).length>0]));closed_count+=1
            else:rejected.append({'kind':'closed_boundary_face','id':i,'reason':'missing/contradictory driving side'})
        network={'unclosed_cut_length_m':cuts.length,'unclosed_dangle_length_m':dangles.length,'invalid_ring_length_m':invalid.length}
    else:network={'reason':'no raw boundaries'}
    seen=set();seams=[];longitudinal=[];siblings=[]
    assoc=data['association']
    next_pairs=association_pairs(assoc,'NEXT_LANE') | {(b,a) for a,b in association_pairs(assoc,'PREVIOUS_LANE')}
    next_ids={};previous_ids={}
    for a,b in next_pairs:
        if a in lookup and b in lookup:
            next_ids.setdefault(a,set()).add(b);previous_ids.setdefault(b,set()).add(a)
    boundary_ids={};rail_ids={}
    available_boundaries={b['id'] for b in boundaries}
    available_lanelines={str(r.get('key',{}).get('map_id')) for r in data['lane_line'] if len(points((r.get('lane_line') or {}).get('line_rail')))>=2}
    for a,b in association_pairs(assoc,'ROAD_BOUNDARY_TO_LANE'):
        if a in available_boundaries:boundary_ids.setdefault(b,set()).add(a)
    for side in ('LEFT','RIGHT'):
        for a,b in association_pairs(assoc,'LANE_TO_'+side+'_BOUNDARY_LANELINE'):
            if b in available_lanelines:rail_ids.setdefault((a,side),set()).add(b)
    for kind in ('LEFT_LANE','RIGHT_LANE'):
        for ai,bi in sorted(association_pairs(assoc,kind)):
            pair=tuple(sorted([ai,bi]))
            if pair in seen or ai not in lookup or bi not in lookup:continue
            seen.add(pair)
            compatible,height_error=lane_height_agreement(lookup[ai],lookup[bi])
            if not compatible:
                rejected.append({'kind':'adjacent_lane_seam','id':':'.join(pair),'lane_ids':[ai,bi],'reason':height_error});continue
            p,error=lateral_seam(lookup[ai],lookup[bi],kind);evidence={'method':'shared_global_station_original_rails'}
            if p is None:
                p,error,evidence=curved_lateral_seam(lookup[ai],lookup[bi],kind)
            if p is not None and not face_height_agreement(p,lookup[ai],lookup[bi]):
                p=None;error='face_local_height_layers_incompatible'
            if p is not None and _boundary_crosses_interior(p,boundary_union):
                p=None;error='original road boundary crosses inferred adjacency seam interior'
            if p is None:rejected.append({'kind':'adjacent_lane_seam','id':':'.join(pair),'lane_ids':[ai,bi],'reason':error});continue
            seams.append(record(p,'adjacent_lane_seam',':'.join(pair),kind,lane_ids=[ai,bi],association_source=sources.get('association'),evidence=evidence))
    for ai,bi in sorted(next_pairs):
        if ai not in lookup or bi not in lookup:continue
        pair=[ai,bi];ident=ai+'>'+bi
        shared_boundaries=sorted(boundary_ids.get(ai,set()) & boundary_ids.get(bi,set()))
        shared_rails={side:sorted(rail_ids.get((ai,side),set()) & rail_ids.get((bi,side),set())) for side in ('LEFT','RIGHT')}
        if (len(next_ids.get(ai,set()))!=1 or len(previous_ids.get(bi,set()))!=1) and not all(shared_rails.values()):
            rejected.append({'kind':'consecutive_lane_seam','id':ident,'lane_ids':pair,'reason':'branch_merge_lacks_shared_original_left_and_right_rails','shared_rails':shared_rails});continue
        compatible,height_error=lane_height_agreement(lookup[ai],lookup[bi])
        if not compatible:
            rejected.append({'kind':'consecutive_lane_seam','id':ident,'lane_ids':pair,'reason':height_error});continue
        support={'road_boundary_ids':shared_boundaries,'lane_line_ids':shared_rails} if shared_boundaries or any(shared_rails.values()) else None
        p,error,evidence=longitudinal_seam(lookup[ai],lookup[bi],support)
        if p is not None and not face_height_agreement(p,lookup[ai],lookup[bi]):
            p=None;error='face_local_height_layers_incompatible'
        if p is not None and _boundary_crosses_interior(p,boundary_union):
            p=None;error='original road boundary crosses consecutive seam interior'
        if p is None:
            rejected.append({'kind':'consecutive_lane_seam','id':ident,'lane_ids':pair,'reason':error});continue
        longitudinal.append(record(p,'consecutive_lane_seam',ident,'NEXT_LANE/PREVIOUS_LANE',lane_ids=pair,association_source=sources.get('association'),evidence=evidence))
    sibling_seen=set()
    for kind in ('BRANCH_SIBLING_LANE','MERGE_SIBLING_LANE'):
        for ai,bi in sorted(association_pairs(assoc,kind)):
            pair=tuple(sorted((ai,bi)))
            if pair in sibling_seen or ai not in lookup or bi not in lookup:continue
            sibling_seen.add(pair)
            common=(previous_ids if kind=='BRANCH_SIBLING_LANE' else next_ids)
            shared=sorted(common.get(ai,set()) & common.get(bi,set()))
            if not shared:
                rejected.append({'kind':'sibling_lane_seam','id':':'.join(pair),'lane_ids':list(pair),'reason':'sibling association lacks common original predecessor/successor'});continue
            a,b=lookup[ai],lookup[bi]
            compatible,height_error=lane_height_agreement(a,b)
            if not compatible:
                rejected.append({'kind':'sibling_lane_seam','id':':'.join(pair),'lane_ids':list(pair),'reason':height_error});continue
            # A virtual branch rail and a passable dashed/virtual peer
            # identify a lane-label seam. Solid/unknown or physical gore
            # boundaries never authorize this construction.
            side_a,side_b=min(((x,y) for x in ('left','right') for y in ('left','right')),key=lambda sides:LineString(a[sides[0]]).distance(LineString(b[sides[1]])))
            va=a['raw'].get(side_a+'_edge_styles') or [];vb=b['raw'].get(side_b+'_edge_styles') or []
            permitted={'VIRTUAL','LONG_DASHED_SINGLE','SHORT_DASHED_SINGLE','DASHED_SINGLE'}
            if not va or not vb or not (set(va)<=permitted and set(vb)<=permitted) or not (set(va)=={'VIRTUAL'} or set(vb)=={'VIRTUAL'}):
                rejected.append({'kind':'sibling_lane_seam','id':':'.join(pair),'lane_ids':list(pair),'reason':'sibling facing rails lack VIRTUAL plus passable dashed/virtual support'});continue
            p,error,evidence=curved_lateral_seam(a,b,'LEFT_LANE' if side_a=='left' else 'RIGHT_LANE',sibling_crossing=True)
            if p is not None and not face_height_agreement(p,a,b):
                p=None;error='face_local_height_layers_incompatible'
            if p is not None and _boundary_crosses_interior(p,boundary_union):
                p=None;error='original road boundary crosses sibling seam interior'
            if p is None:
                rejected.append({'kind':'sibling_lane_seam','id':':'.join(pair),'lane_ids':list(pair),'reason':error});continue
            evidence.update(common_topological_lane_ids=shared,facing_edge_styles=[sorted(set(va)),sorted(set(vb))])
            siblings.append(record(p,'sibling_lane_seam',':'.join(pair),kind,lane_ids=[ai,bi],association_source=sources.get('association'),evidence=evidence))
    opposite=[];opposite_seen=set()
    original_markings={str(r.get('key',{}).get('map_id')):r.get('lane_line') or {} for r in data['lane_line']}
    for kind,side in [('LEFT_OPPOSITE_LANE','left'),('RIGHT_OPPOSITE_LANE','right')]:
        pairs=association_pairs(assoc,kind)
        for ai,bi in sorted(pairs):
            pair=tuple(sorted((ai,bi)))
            if pair in opposite_seen or ai not in lookup or bi not in lookup:continue
            opposite_seen.add(pair)
            compatible,height_error=lane_height_agreement(lookup[ai],lookup[bi])
            if not compatible:
                rejected.append({'kind':'opposite_lane_seam','id':':'.join(pair),'lane_ids':list(pair),'reason':height_error});continue
            if (bi,ai) not in pairs:
                rejected.append({'kind':'opposite_lane_seam','id':':'.join(pair),'lane_ids':list(pair),'reason':'opposite-lane association is not reciprocal'});continue
            shared=rail_ids.get((ai,side.upper()),set()) & rail_ids.get((bi,side.upper()),set())
            p,error,evidence=opposite_lane_seam(lookup[ai],lookup[bi],side,{k:original_markings[k] for k in shared if k in original_markings})
            if p is not None and not face_height_agreement(p,lookup[ai],lookup[bi]):
                p=None;error='face_local_height_layers_incompatible'
            if p is not None and _boundary_crosses_interior(p,boundary_union):
                p=None;error='original road boundary crosses opposite divider seam interior'
            if p is None:
                rejected.append({'kind':'opposite_lane_seam','id':':'.join(pair),'lane_ids':list(pair),'reason':error});continue
            opposite.append(record(p,'opposite_lane_seam',':'.join(pair),kind,lane_ids=list(pair),association_source=sources.get('association'),marking_source=sources.get('lane_line'),evidence=evidence))
    local=segmented_surfaces(data,lookup,boundaries,boundary_union,rejected)
    island_union=unary_union([geom(r) for r in islands]); surfaces+=seams+longitudinal+siblings+opposite+local
    # Lane and intersection polygons stay independent for membership; DAC gets island-subtracted surfaces.
    drivable=[]
    for r in lanes+intersections+surfaces:
        p=geom(r).difference(island_union) if not island_union.is_empty else geom(r)
        for i,g in enumerate(parts(p)):
            drivable.append({**r,'geometry':mapping(g),'part':i})
    quality='topology_enriched_partial' if surfaces else 'lane_intersection_fallback'
    if not drivable:quality='unavailable'
    local_context={lid:{'associated_boundary_ids':sorted(boundary_ids.get(lid,set())),
                        'source_fields':sorted(v['raw']),
                        'rail_xyz':{s:v['raw'].get(s+'_rail') or [] for s in ('left','right')},
                        'rail_vertex_counts':{s:len(v['raw'].get(s+'_rail') or []) for s in ('left','right')},
                        'rejection_indices':[i for i,r in enumerate(rejected) if lid in r.get('lane_ids',[])]}
                   for lid,v in lookup.items()}
    # Subtract islands ONCE from the union. Unioning many independently cut
    # faces can create roundoff slivers along identical island boundaries.
    coverage,union_method=exact_surface_union([geom(r) for r in lanes+intersections+surfaces])
    if not island_union.is_empty:
        coverage=coverage.difference(island_union)
    return {'schema':MAP_SCHEMA,'scene_uuid':task['scene_uuid'],'coordinate_system':'NuRec world XY metres','policy':{**POLICY,'local_segment_faces':'explicit association, shared local arc support, segment-aligned side/style attributes, original XYZ within 0.5m; no extrapolation','attribute_transition':'unequal endpoint labels rejected unless exact segment value provided'},'sources':sources,'table_errors':errors,'lanes':lanes,'intersections':intersections,'islands':islands,'boundaries':boundaries,'drivable':drivable,'coverage_geometry':mapping(coverage),'local_context':local_context,'metadata':{'quality_status':quality,'coverage_union_method':union_method,'lane_count':len(lanes),'raw_lane_count':len(raw_lanes),'unresolved_raw_lane_ids':sorted(set(raw_lanes)-set(lookup)),'intersection_count':len(intersections),'island_count':len(islands),'closed_boundary_face_count':closed_count,'adjacent_lane_seam_count':len(seams),'consecutive_lane_seam_count':len(longitudinal),'sibling_lane_seam_count':len(siblings),'opposite_lane_seam_count':len(opposite),'local_segment_face_count':len(local),'outer_boundary_strip_count':sum(r['kind']=='outer_boundary_strip' for r in local),'local_lane_fallback_count':sum('fallback_source' in r for r in lanes),'boundary_count':len(boundaries),'boundary_network':network,'rejected':rejected,'validity_scope':'per queried corner; covered / boundary_supported_violation / undetermined','note':'unknown is localized with source IDs and failed construction conditions; no automatic passing'}}

def load_cache(path):
    with gzip.open(path,'rt') as f:return json.load(f)

def export_map(task,path):
    data=build_map(task);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path,'wt') as f:json.dump(data,f,allow_nan=False)
    return data

def boundary_confirmed(point,support_point,cache):
    """Confirm only a real boundary crossing or strict island containment."""
    if '_boundary_tree' not in cache:
        segments=[];meta=[]
        for b in cache['boundaries']:
            xy=np.asarray(b['xy']);left=b['left'] or [];right=b['right'] or []
            for i,(a,z) in enumerate(zip(xy[:-1],xy[1:])):
                lv,_=segment_attribute(left,len(xy),i);rv,_=segment_attribute(right,len(xy),i)
                segments.append(LineString([a,z]));meta.append((b['id'],a,z,lv,rv))
        cache['_boundary_tree']=STRtree(segments);cache['_boundary_segments']=segments;cache['_boundary_meta']=meta
        cache['_island_geometry']=[(r['id'],geom(r)) for r in cache['islands']]
    p=Point(*point)
    for ident,poly in cache['_island_geometry']:
        if poly.contains(p):return {'kind':'road_island','id':ident}
    if support_point is None:return None
    link=LineString([support_point,point])
    for idx in cache['_boundary_tree'].query(link,predicate='intersects'):
        seg=cache['_boundary_segments'][idx];ident,a,z,left,right=cache['_boundary_meta'][idx];hit=seg.intersection(link)
        if hit.is_empty or hit.geom_type!='Point' or hit.distance(Point(*a))<=1e-7 or hit.distance(Point(*z))<=1e-7:continue
        d=z-a;cross=d[0]*(point[1]-a[1])-d[1]*(point[0]-a[0]);side=left if cross>0 else right
        if side=='NOT_DRIVABLE':
            if cache.get('local_context'):
                if '_local_lane_tree' not in cache:
                    cache['_local_lane_geoms']=[geom(r) for r in cache['lanes']]
                    cache['_local_lane_tree']=STRtree(cache['_local_lane_geoms'])
                near=int(cache['_local_lane_tree'].nearest(Point(support_point)))
                lid=cache['lanes'][near]['id']
                if ident not in cache['local_context'].get(lid,{}).get('associated_boundary_ids',[]):continue
                return {'kind':'road_boundary','id':ident,'associated_lane_id':lid}
            return {'kind':'road_boundary','id':ident}
    return None


def local_map_status(point, covered, evidence, cache):
    """Evidence status is separate from strict covers and never alters a score."""
    if covered:
        return {'map_evaluable':True,'status':'covered_by_supported_surface','reasons':[]}
    if evidence:
        return {'map_evaluable':True,'status':'boundary_supported_violation','reasons':[],
                'source_evidence':evidence}
    if cache is None or not cache.get('lanes'):
        return {'map_evaluable':False,'status':'undetermined','reasons':['missing_lane_geometry']}
    if '_local_lane_tree' not in cache:
        cache['_local_lane_geoms']=[geom(r) for r in cache['lanes']]
        cache['_local_lane_tree']=STRtree(cache['_local_lane_geoms'])
    idx=int(cache['_local_lane_tree'].nearest(Point(point)))
    lane=cache['lanes'][idx];lid=lane['id'];ctx=cache.get('local_context',{}).get(lid,{})
    local_rail_segments={}
    for side,rr in ctx.get('rail_xyz',{}).items():
        if len(rr)>1:
            local_rail_segments[side]=min(range(len(rr)-1),key=lambda i:LineString(points(rr[i:i+2])).distance(Point(point)))
    rejection_indices=[]
    rejected=cache['metadata'].get('rejected',[])
    for i in ctx.get('rejection_indices',[]):
        r=rejected[i]
        if 'lane_side' in r and 'lane_segment' in r and r['lane_segment']!=local_rail_segments.get(r['lane_side']):
            continue
        if 'segments' in r and 'facing_sides' in r:
            pos=r['lane_ids'].index(lid)
            if r['segments'][pos]!=local_rail_segments.get(r['facing_sides'][pos]):continue
        rejection_indices.append(i)
    reasons=sorted({rejected[i]['reason'] for i in rejection_indices})
    if not ctx.get('associated_boundary_ids'):
        reasons.append('nearest_lane_has_no_original_ROAD_BOUNDARY_TO_LANE_association')
    if not reasons:
        reasons=['point_outside_all_supported_local_arc_faces; no_source_authority_for_extension']
    return {'map_evaluable':False,'status':'undetermined','nearest_lane_id':lid,
            'nearest_lane_distance_m':float(cache['_local_lane_geoms'][idx].distance(Point(point))),
            'associated_boundary_ids':ctx.get('associated_boundary_ids',[]),
            'nearest_source_rail_segments':local_rail_segments,
            'rejection_indices':rejection_indices,'reasons':reasons}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    tasks=json.loads(Path(a.manifest).read_text())['tasks'];by={}
    for t in tasks:by.setdefault(t['scene_uuid'],t)
    result=[]
    for scene,t in sorted(by.items()):
        p=Path(a.out)/f'{scene}.json.gz'
        try:d=export_map(t,p);result.append({'scene_uuid':scene,'cache':str(p),**d['metadata']})
        except Exception as e:
            d={'schema':MAP_SCHEMA,'scene_uuid':scene,'error':f'{type(e).__name__}: {e}','lanes':[],'intersections':[],'drivable':[],'islands':[],'boundaries':[],'sources':{},'metadata':{'quality_status':'unavailable','raw_information_incomplete':True}}
            with gzip.open(p,'wt') as f:json.dump(d,f)
            result.append({'scene_uuid':scene,'error':d['error'],'quality_status':'unavailable'})
        print(scene,result[-1].get('quality_status'),flush=True)
    (Path(a.out)/'map_build_summary.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
