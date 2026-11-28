"""Read optional pedestrian regions from the source scene."""
import hashlib
import io
import zipfile

import numpy as np
from shapely.geometry import Polygon, mapping
from shapely.ops import unary_union

def pedestrian_regions(usdz_path):
    """Preserve available original crosswalk/walkway polygon semantics only."""
    import pyarrow.parquet as pq
    regions, status = [], {}
    with zipfile.ZipFile(usdz_path) as archive:
        for table in ('crosswalk', 'walkway', 'sidewalk', 'pedestrian_area'):
            name = f'clipgt/{table}.parquet'
            if name not in archive.namelist():
                status[table] = 'not present in source USDZ'
                continue
            raw = archive.read(name)
            rows = pq.read_table(io.BytesIO(raw)).to_pylist()
            accepted, rejected = 0, []
            for row in rows:
                value = row.get(table) or {}
                ident = str((row.get('key') or {}).get('map_id'))
                xy = [[float(p['x']), float(p['y'])] for p in value.get('location') or []]
                if len(xy) < 3:
                    rejected.append(dict(id=ident, reason='no original polygon location'))
                    continue
                polygon = Polygon(xy)
                if not polygon.is_valid or polygon.is_empty or polygon.area <= 0:
                    rejected.append(dict(id=ident, reason='invalid original polygon; unchanged'))
                    continue
                regions.append(dict(id=ident, kind=table, geometry=mapping(polygon),
                                    source=f'{usdz_path}!{name}'))
                accepted += 1
            status[table] = dict(source=f'{usdz_path}!{name}', sha256=hashlib.sha256(raw).hexdigest(),
                                 raw_count=len(rows), rendered_count=accepted, rejected=rejected)
    return regions, status
