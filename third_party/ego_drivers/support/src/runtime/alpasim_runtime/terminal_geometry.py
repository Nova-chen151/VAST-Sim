"""Diagnostic-only raw rectangle predicate; never the online stop criterion.

CCFM comparison's existing planar rectangle predicate, without model imports.

Corner arithmetic and intersects semantics match KELISBU/CCFM
fdb43d54e79488acc86106f0fab1498c328a8964 geometry_utils._get_bounding_box.
Extents are [longitudinal length, lateral width]. No padding or epsilon.
"""
import numpy as np
from shapely.geometry import LineString, Polygon


def rectangle(actor):
    x, y, yaw = actor['x'], actor['y'], actor['heading']
    sin, cos = np.sin(yaw), np.cos(yaw)
    width, length = actor['extent'][0] / 2, actor['extent'][1] / 2
    return Polygon([
        [x + width*cos - length*sin, y + width*sin + length*cos],
        [x + width*cos + length*sin, y + width*sin - length*cos],
        [x - width*cos + length*sin, y - width*sin - length*cos],
        [x - width*cos - length*sin, y - width*sin + length*cos],
    ])


def contact_detail(ego_box, other_box, object_id):
    if not ego_box.intersects(other_box):
        return None
    p1, p2, p3, p4 = ego_box.exterior.coords[:-1]
    sides = [(p1,p2), (p3,p4), (p1,p4), (p2,p3)]
    lengths = [other_box.intersection(LineString(p)).length for p in sides]
    overlap = ego_box.intersection(other_box)
    return {'object_id': object_id,
            'ego_contact_side': ['FRONT','REAR','SIDE','SIDE'][int(np.argmax(lengths))],
            'ego_edge_intersection_lengths_m': lengths,
            'intersection_area_m2': overlap.area,
            'contact_position_world': list(overlap.centroid.coords)[0]}


def contacts(actors, include_background=True):
    boxes = {key: rectangle(a) for key,a in actors.items()}
    ego = boxes['EGO']
    hits = [c for key, box in boxes.items() if key != 'EGO'
            if (c := contact_detail(ego, box, key)) is not None]
    background = []
    if include_background:
        keys = [k for k in boxes if k != 'EGO']
        bounds = np.array([boxes[k].bounds for k in keys]).reshape(-1,4)
        for i,key in enumerate(keys):
            # Exact bounding-box rejection; does not add a collision tolerance.
            candidates = np.flatnonzero((bounds[i,0] <= bounds[i+1:,2]) &
                (bounds[i,2] >= bounds[i+1:,0]) & (bounds[i,1] <= bounds[i+1:,3]) &
                (bounds[i,3] >= bounds[i+1:,1])) + i + 1
            for j in candidates:
                if boxes[key].intersects(boxes[keys[j]]):
                    background.append([key,keys[j]])
    return hits, background
