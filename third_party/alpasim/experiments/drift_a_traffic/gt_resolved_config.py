"""Reuse a selected GT run's resolved ego configuration without changing policy."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml


def deduplicate_exact_observers(runtime: dict, driver: dict) -> list[dict]:
    """Remove repeated observer declarations, never change policy camera input."""
    required = set(driver.get('inference', {}).get('use_cameras', []))
    seen, cameras, removals = {}, [], []
    for index, camera in enumerate(runtime['simulation_config']['cameras']):
        identity = camera['logical_id']
        if identity not in seen:
            seen[identity] = (index, camera)
            cameras.append(camera)
            continue
        first_index, first = seen[identity]
        if identity in required:
            raise ValueError('Duplicate required driver camera: ' + identity)
        if first != camera or first.get('observer_only') is not True:
            raise ValueError('Conflicting or non-observer duplicate camera: ' + identity)
        removals.append(dict(logical_id=identity, kept_original_index=first_index,
                             removed_original_index=index, original_configuration=copy.deepcopy(camera),
                             reason='exact_repeated_observer_only_declaration'))
    runtime['simulation_config']['cameras'] = cameras
    return removals


def apply_gt_resolved(run: Path, task: dict) -> dict | None:
    contract = task.get('gt_resolved_config')
    if not contract:
        return None
    sources = {}
    for name, entry in contract['files'].items():
        path = Path(entry['path'])
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry['sha256']:
            raise ValueError('Frozen GT configuration changed: ' + str(path))
        sources[name] = yaml.safe_load(raw)
    current = yaml.safe_load((run / 'generated-user-config-0.yaml').read_text())
    runtime = copy.deepcopy(sources['generated-user-config-0.yaml'])
    if runtime['scenes'][0]['scene_id'] != task['scene_id']:
        raise ValueError('GT configuration scene does not match task')
    runtime['prometheus'] = current.get('prometheus', runtime.get('prometheus'))
    runtime['enable_autoresume'] = False
    runtime['max_rollout_retries'] = 0
    observer_removals = deduplicate_exact_observers(runtime, sources['driver-config.yaml'])
    runtime['endpoints']['trafficsim']['skip'] = False
    for name in ('driver', 'renderer', 'controller', 'physics'):
        if runtime['endpoints'].get(name, {}).get('skip', False):
            raise ValueError('Formal GT counterpart disables required service: ' + name)
    (run / 'generated-user-config-0.yaml').write_text(yaml.safe_dump(runtime, sort_keys=False))
    for name in ('driver-config.yaml', 'controller-config.yaml', 'eval-config.yaml'):
        value = copy.deepcopy(sources[name])
        if name == 'eval-config.yaml':
            value.setdefault('video', {})['render_video'] = False
        (run / name).write_text(yaml.safe_dump(value, sort_keys=False))
    evidence = dict(source=contract, purpose='Only background backend, official termination and isolated service endpoints change; GT ego policy fields remain intact',
                    runtime_cameras=runtime['simulation_config']['cameras'], driver=sources['driver-config.yaml'],
                    controller=sources['controller-config.yaml'],
                    exact_observer_duplicate_removals=observer_removals,
                    observer_duplicate_removal_count=len(observer_removals))
    (run / 'gt_configuration_reuse.json').write_text(json.dumps(evidence, indent=2) + '\n')
    return evidence
