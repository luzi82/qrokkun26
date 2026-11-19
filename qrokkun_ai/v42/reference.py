"""Pin saved Pv40 descriptive reference, without tensor loads or reevaluation."""
import hashlib
import json
from pathlib import Path
from qrokkun_ai.v40.protocol import checked_hash, SCHEDULE, FINAL_SEEDS, validate_record

def pin_reference(root, stop=lambda:False):
    root=Path(root); pins={}; held={}
    names=['manifest.json','closed.json','status.json','best.json','terminal.json','final.json','final-status.json','final-best.json','final-terminal.json']
    for name in names:
        if stop(): raise InterruptedError('owner stop')
        data=(root/name).read_bytes()
        pins[name]=hashlib.sha256(data).hexdigest(); held[name]=json.loads(data)
    m=held['manifest.json']; c=held['closed.json']; s=m['semantic']; f=held['final.json']
    from qrokkun_ai.v40.run import arm_hyperparameters
    from qrokkun_ai.v40.roles import arm_contract
    contract=arm_contract('Pv40')
    if m['arm']!='Pv40' or s['hyperparameters']!=arm_hyperparameters('Pv40'): raise ValueError('Pv40 reference role')
    for k in ('updates','episodes','cap','hidden','workers','seed','teacher_enabled','ppo_weight','entropy_coef','ppo_weight_mode'):
        if s[k]!=contract[k]: raise ValueError('Pv40 reference '+k)
    if (s['initial_player_state_sha']!=contract['initial_state_sha'] or s['nonformal'] or not c['formal']
        or s['checkpoint_boundaries']!=SCHEDULE or s['validation_boundaries']!=SCHEDULE
        or c['completed_updates']!=1000 or c['latest_validated_update']!=1000
        or c['manifest_sha']!=pins['manifest.json'] or c['source_tree_sha']!=s['source_tree_sha']
        or checked_hash(root/'source.tar',stop)!=m['source_archive_sha']): raise ValueError('Pv40 saved closure')
    pins['source.tar']=m['source_archive_sha']
    for name in ('status.json','final-status.json'):
        status=held[name]
        if status['status']!='complete' or status['errors'] or status['owner_stop']: raise ValueError('Pv40 status')
    if f['status']!='complete' or f['spawner_offset']!=24000000: raise ValueError('Pv40 final')
    for label,u in [('best',c['best_update']),('terminal',1000)]:
        r=f['results'][label]; name=f'checkpoint-{u:06d}.pt'
        if (held[label+'.json']!={'update':u,'checkpoint':name} or r!=held['final-'+label+'.json']
            or r['update']!=u or r['file_sha']!=c['checkpoint_hashes'][name]
            or r['state_sha']!=c['checkpoint_states'][name]
            or checked_hash(root/name,stop)!=r['file_sha']
            or r['player_mode']!='argmax' or r['spawner_mode']!='stochastic'
            or [x['seed'] for x in r['episodes']]!=FINAL_SEEDS): raise ValueError('Pv40 selected final identity')
        pins[name]=r['file_sha']
        for row in r['episodes']:
            validate_record(row)
            if row['state_sha']!=r['state_sha']: raise ValueError('Pv40 row identity')
    return dict(root=str(root.resolve()),pins=pins,source_commit=s['source_commit'],source_tree_sha=s['source_tree_sha'])
