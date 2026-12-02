"""Pv46 schedules, source archival (v46 closure), and preserved Pv37 control pin verification."""
from __future__ import annotations

import re
import tarfile

from qrokkun_ai.v35.protocol import FINAL_SEEDS, better, paired
from qrokkun_ai.v38.protocol import validate_record
from qrokkun_ai.v40.protocol import (
    OLD_COMMIT,
    OLD_DIGEST,
    checked_hash,

    expected_control_names,

    main as _v40_protocol_main,

    read,
    read_pinned_json,
    require_coverage,
)

from .fingerprint import ROOT, source_files

SCHEDULE = list(range(0, 1001, 10))
RL_SCHEDULE = list(range(10, 1001, 10))


def training_seeds(update: int, episodes: int = 20) -> list[int]:
    u = int(update)
    ep = int(episodes)
    return list(range(100000 + (u - 1) * ep, 100000 + u * ep))


def archive_source(commit: str, destination) -> None:
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("explicit 40-hex source commit required")
    paths = source_files()
    with tarfile.open(destination, "x", pax_headers={"qrokkun.source_commit": commit}) as archive:
        for p in paths:
            archive.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)


def prepare_control(root, stop=lambda: False):
    from pathlib import Path
    import hashlib
    from qrokkun_ai.v46.final import closure
    from qrokkun_ai.v46.fingerprint import source_files as old_files, source_digest as old_digest
    from qrokkun_ai.v40.protocol import consume_control as old_control
    root = Path(root)
    if root.resolve() != Path('/mnt/minion/88_minion_rw/projects/qrokkun26/runs/20261202-1423-pv46-set-attn-turn-escape-u1000').resolve():
        raise ValueError('owner fixes saved Pv46 control location')
    m, c = closure(root, stop)
    if c['best_update'] != 460:
        raise ValueError('saved Pv46 BEST460 required')
    # v46 closure must run under its own original imported globals, never v47 bindings.
    h = hashlib.sha256()
    with tarfile.open(root/'source.tar') as archive:
        for path in old_files():
            name = str(path.relative_to(ROOT))
            h.update(name.encode()); h.update(archive.extractfile(name).read())
    if h.hexdigest() != old_digest(): raise ValueError('Pv46 source archive contents')
    old_pins = m['semantic']['control_pins_path']
    import json
    old_payload = json.loads(Path(old_pins).read_text())
    if old_control(old_payload['control_dir'], old_pins, stop) != m['semantic']['control_pin']:
        raise ValueError('indirect Pv37 control changed')
    names = expected_control_names() | {'workers.json','final-workers.json'}
    pins = {n: checked_hash(root/n, stop) for n in sorted(names)}
    pins['@indirect_pins'] = checked_hash(old_pins, stop)
    f, fs = read(root,'final.json'), read(root,'final-status.json')
    if f['status'] != 'complete' or fs['status'] != 'complete' or fs['errors'] or fs['owner_stop']:
        raise ValueError('Pv46 final incomplete')
    for label, u in [('best',460),('terminal',1000)]:
        r = f['results'][label]
        if r != read(root,'final-'+label+'.json') or r['update'] != u or r['file_sha'] != pins[f'checkpoint-{u:06d}.pt'] or r['state_sha'] != c['checkpoint_states'][f'checkpoint-{u:06d}.pt']:
            raise ValueError('Pv46 final identity')
        if [x['seed'] for x in r['episodes']] != FINAL_SEEDS or r['player_mode'] != 'argmax' or r['spawner_mode'] != 'stochastic':
            raise ValueError('Pv46 final coverage')
        for row in r['episodes']: validate_record(row)
    from qrokkun_ai.v46.adapter import validate_worker_coverage
    workers = read(root,'final-workers.json')
    validate_worker_coverage(workers, 10, [r['pid'] for r in workers])
    if any(r.get('frozen_S_verified') is not True or r.get('cuda_initialized') is not False or r.get('source_tree_sha') != old_digest() for r in workers):
        raise ValueError('Pv46 final worker identity')
    return pins

def freeze_control(root, destination, stop=lambda: False):
    import json
    from pathlib import Path
    payload = dict(schema='pv47_saved_pv46_v1', control_dir=str(Path(root).resolve()), pins=prepare_control(root,stop))
    with Path(destination).open('x') as stream: json.dump(payload,stream,indent=2,sort_keys=True)
    return payload

def consume_control(root, pin_path, stop=lambda: False):
    import json
    from pathlib import Path
    payload = json.loads(Path(pin_path).read_text())
    if payload['schema'] != 'pv47_saved_pv46_v1' or payload['control_dir'] != str(Path(root).resolve()):
        raise ValueError('Pv47 control identity')
    if prepare_control(root,stop) != payload['pins']: raise ValueError('Pv46 control changed')
    return payload['pins']

def main(argv=None):
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--control-dir',required=True); p.add_argument('--control-pins',required=True)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args(argv)
    (consume_control if a.verify else freeze_control)(a.control_dir,a.control_pins)
    return 0

if __name__ == '__main__': raise SystemExit(main())
