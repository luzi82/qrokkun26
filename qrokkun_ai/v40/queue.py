"""Exclusive fixed serial queue; no retries, no deadline extension."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import sys
import time
from .protocol import freeze_control
from .supervise import supervise_owned, preflight
from .run import json_write

def deadlines(queue_end, arm_start):
    end=min(queue_end,arm_start+57600)
    if end-arm_start<=3720: raise ValueError('insufficient remaining queue budget')
    return end,end-3600,end-120

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('queue-dir','runs-dir','control-dir','scratch','source-commit','stop-path','spawner-checkpoint'):
        p.add_argument('--'+key,required=True)
    a=p.parse_args(argv)
    start=time.time(); end=start+115200
    queue=Path(a.queue_dir); queue.mkdir(parents=True,exist_ok=False)
    zone=ZoneInfo('Asia/Hong_Kong')
    record=dict(start_epoch=start,deadline_epoch=end,timezone=zone.key,
        start_hkt=datetime.fromtimestamp(start,zone).isoformat(),
        deadline_hkt=datetime.fromtimestamp(end,zone).isoformat(),arms=[],errors=[],owner_stop=[])
    def stopped():
        owner=Path(a.stop_path).exists()
        expired=time.time()>=end
        if owner and 'owner STOP' not in record['owner_stop']: record['owner_stop'].append('owner STOP')
        if expired and 'global deadline' not in record['errors']: record['errors'].append('global deadline')
        return owner or expired
    def check():
        if stopped(): raise InterruptedError('queue stop or deadline')
    def persist(): json_write(queue/'queue.json',record)
    persist()
    try:
        check()
        pins=queue/'control-pins.json'
        freeze_control(a.control_dir,pins,stopped)
        Path(a.runs_dir).mkdir(parents=True,exist_ok=True)
        for role in ('Pv40','Pv41'):
            check()
            arm_start=time.time(); deadline,_,_=deadlines(end,arm_start)
            out=Path(a.runs_dir)/(datetime.fromtimestamp(arm_start,zone).strftime('%Y%m%d-%H%M%S')+'-'+role.lower())
            if out.exists(): raise FileExistsError(out)
            from argparse import Namespace
            arm=Namespace(**vars(a),out_dir=str(out),control_pins=str(pins),deadline_epoch=deadline,device='cuda',smoke=False)
            pre=queue/(role+'-preflight'); pre.mkdir(exist_ok=False); preflight(arm,pre)
            args=['--role',role]
            for key in ('out_dir','control_dir','control_pins','scratch','source_commit','stop_path','spawner_checkpoint','deadline_epoch'):
                args+=['--'+key.replace('_','-'),str(getattr(arm,key))]
            row=dict(role=role,out_dir=str(out),start_epoch=arm_start,deadline_epoch=deadline)
            record['arms'].append(row); persist()
            result=supervise_owned([sys.executable,'-m','qrokkun_ai.v40.supervise',*args,'--controller'],str(out)+'.launcher',deadline,a.stop_path)
            row['result']=result; persist()
            if not result['success']: raise RuntimeError(role+' failed; successors blocked')
            check()
        check()
        from .compare import compare_arms
        compare_arms(record['arms'][0]['out_dir'],record['arms'][1]['out_dir'],queue/'comparison.json',stop=stopped)
        check()
        record['status']='complete'; persist(); return 0
    except BaseException as exc:
        record['errors'].append(repr(exc))
        stopped()
        record['status']='failed'; persist(); raise

if __name__=='__main__': raise SystemExit(main())
