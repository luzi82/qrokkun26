"""Version-local identity and frozen original Pv40 control coverage."""
import json
import hashlib
import re
import tarfile
from pathlib import Path
from qrokkun_ai.v24.core import file_hash
from qrokkun_ai.v35.protocol import paired, FINAL_SEEDS, better
from qrokkun_ai.v38.protocol import validate_record
from .fingerprint import ROOT, source_files

SCHEDULE = list(range(0,1001,10))
OLD_COMMIT = 'e5684147ab8821f835579885658353fd5db26894'
OLD_DIGEST = 'e4ae2dd368241a100a2fc5a9c29184413ad873fc9da93d0eb4b9acb733320d7f'

def training_seeds(update):
    return list(range(100000+(update-1)*20,100000+update*20))

def read(root, name): return json.loads((Path(root)/name).read_text())

def checked_hash(path, stop=lambda:False):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while True:
            if stop(): raise InterruptedError('owner stop')
            block=stream.read(1024*1024)
            if not block: break
            digest.update(block)
    if stop(): raise InterruptedError('owner stop')
    return digest.hexdigest()

def read_pinned_json(root, name, pins, stop=lambda:False):
    """Parse precisely the bytes checked against the already frozen identity."""
    if stop(): raise InterruptedError('owner stop')
    data=(Path(root)/name).read_bytes()
    if stop(): raise InterruptedError('owner stop')
    if hashlib.sha256(data).hexdigest()!=pins[name]: raise ValueError('control JSON bytes changed: '+name)
    result=json.loads(data)
    if stop(): raise InterruptedError('owner stop')
    return result

def expected_control_names():
    return {'manifest.json','closed.json','status.json','initial.json','best.json','latest.json','terminal.json',
        'updates.jsonl','final.json','final-status.json','final-best.json','final-terminal.json','source.tar'} | {
        f'{prefix}-{u:06d}.{suffix}' for u in SCHEDULE for prefix,suffix in [('checkpoint','pt'),('evaluation','json')]}

def require_coverage(pins):
    if set(pins) != expected_control_names(): raise ValueError('control pin coverage must be generated from 0,10..1000')

def prepare_control(root, stop=lambda:False):
    """Validate original Pv40 against its own closure, without loading tensors."""
    from qrokkun_ai.v40.final import closure
    from qrokkun_ai.v40.fingerprint import source_files as old_files
    root=Path(root)
    pins={name:checked_hash(root/name,stop) for name in sorted(expected_control_names())}
    m,c=closure(root,stop)
    s=m['semantic']
    if (m['arm']!='Pv40' or s['source_commit']!=OLD_COMMIT or s['source_tree_sha']!=OLD_DIGEST
        or c['best_update']!=980 or s['validation']!=16
        or s['P_offset']!=26000000 or s['S_train_offset']!=25000000
        or s['S_validation_offset']!=24000000 or s['permutation_seed']!=27000017
        or s['difficulty_train']!=0 or s['difficulty_validation']!=0):
        raise ValueError('original Pv40 protocol identity')
    digest=hashlib.sha256()
    with tarfile.open(root/'source.tar') as archive:
        for path in old_files():
            if stop(): raise InterruptedError('owner stop')
            name=str(path.relative_to(ROOT))
            digest.update(name.encode()); digest.update(archive.extractfile(name).read())
    if digest.hexdigest()!=OLD_DIGEST: raise ValueError('original Pv40 source archive')
    f=read_pinned_json(root,'final.json',pins,stop)
    fs=read_pinned_json(root,'final-status.json',pins,stop)
    if f['status']!='complete' or fs['status']!='complete' or fs['errors'] or fs['owner_stop'] or f['spawner_offset']!=24000000:
        raise ValueError('old final closure')
    for label,u in [('best',980),('terminal',1000)]:
        r=f['results'][label]; name=f'checkpoint-{u:06d}.pt'
        if (read_pinned_json(root,'final-'+label+'.json',pins,stop)!=r
            or r['update']!=u or r['file_sha']!=pins[name]
            or r['state_sha']!=c['checkpoint_states'][name]
            or r['player_mode']!='argmax' or r['spawner_mode']!='stochastic'
            or [x['seed'] for x in r['episodes']]!=FINAL_SEEDS): raise ValueError('old final identity')
        for row in r['episodes']:
            validate_record(row)
            if row['state_sha']!=r['state_sha']: raise ValueError('old final row identity')
    teacher=read(Path(__file__).parent,'contract.json')['teacher']
    if pins['checkpoint-000980.pt']!=teacher['file_sha'] or c['checkpoint_states']['checkpoint-000980.pt']!=teacher['state_sha']:
        raise ValueError('teacher/control identity')
    if any(checked_hash(root/name,stop)!=sha for name,sha in pins.items()): raise ValueError('control changed during validation')
    return pins

def archive_source(commit, destination):
    if not re.fullmatch('[0-9a-f]{40}',commit): raise ValueError('explicit source commit required')
    paths=source_files()
    with tarfile.open(destination,'x',pax_headers={'qrokkun.source_commit':commit}) as archive:
        for p in paths: archive.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)


def freeze_control(root, destination, stop=lambda:False):
    """Predeclare the complete control identity before scientific execution."""
    pins=prepare_control(root, stop)
    payload=dict(schema='pv43_control_pins_v1',control_dir=str(Path(root).resolve()),pins=pins)
    with Path(destination).open('x') as stream:
        json.dump(payload,stream,sort_keys=True,indent=2)
    return payload

def consume_control(root, pin_path, stop=lambda:False):
    if stop(): raise InterruptedError('owner stop')
    payload=json.loads(Path(pin_path).read_text())
    if stop(): raise InterruptedError('owner stop')
    if payload['schema']!='pv43_control_pins_v1' or payload['control_dir']!=str(Path(root).resolve()):
        raise ValueError('frozen control location/schema')
    require_coverage(payload['pins'])
    if prepare_control(root,stop)!=payload['pins']: raise ValueError('frozen control changed')
    if stop(): raise InterruptedError('owner stop')
    return payload['pins']

def main(argv=None):
    import argparse
    p=argparse.ArgumentParser(description='Freeze validated original Pv40 hashes; no tensor loads')
    p.add_argument('--control-dir',required=True)
    p.add_argument('--control-pins',required=True)
    a=p.parse_args(argv)
    freeze_control(a.control_dir,a.control_pins)
    return 0

if __name__=='__main__': raise SystemExit(main())
