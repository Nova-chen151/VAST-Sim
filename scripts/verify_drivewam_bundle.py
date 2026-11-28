#!/usr/bin/env python3
"""Reconstruct the supplied DriveWAM bundle's missing verification record.

The original download manifest is required, and every actual byte is hashed before
publishing the record. No download, model loading, or source-weight mutation occurs.
On HPC, run this I/O-intensive check inside a Slurm allocation.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import tempfile


def verify(root):
    root = Path(root).resolve()
    weights = root / 'checkpoints/ego/DriveWAM'
    catalog = json.loads((root / 'checkpoints/imported_files.json').read_text())['files']
    by_path = {row['path']: row for row in catalog}
    records = []
    for name in ['physicalai/config.json', 'physicalai/diffusion_pytorch_model.safetensors']:
        path = weights / name
        if not path.resolve().is_relative_to(weights.resolve()):
            raise ValueError('DriveWAM file escapes its weight directory: ' + name)
        record = by_path[str(path.relative_to(root))]
        expected = record.get('sha256')
        if not expected or len(expected) != 64:
            raise ValueError('No supplied source checksum for ' + name)
        if path.stat().st_size != record['bytes']:
            raise ValueError('DriveWAM file size mismatch: ' + name)
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError('DriveWAM checksum mismatch: ' + name)
        records.append(dict(file=name, size=record['bytes'], sha256=expected))
    marker = weights / 'verified_files.json'
    if marker.exists():
        existing = json.loads(marker.read_text())
        if existing.get('files') != records:
            raise FileExistsError('Existing verification record differs: ' + str(marker))
        return marker
    data = dict(files=records, verification='full_sha256_against_supplied_source_manifest',
                generated_by='VAST/scripts/verify_drivewam_bundle.py')
    fd, temporary = tempfile.mkstemp(prefix='.verified.', suffix='.tmp', dir=weights)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(data, stream, indent=2)
            stream.write('\n')
        os.link(temporary, marker)  # Atomic, with no overwrite of any existing file.
    finally:
        Path(temporary).unlink(missing_ok=True)
    return marker


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    print(verify(parser.parse_args().root))
