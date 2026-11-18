"""Descriptive coefficient comparison of corresponding saved final roles."""
from .protocol import read, paired, FINAL_SEEDS
from .run import json_write

def compare_arms(pv40,pv41,destination,stop=lambda:False):
    def check():
        if stop(): raise InterruptedError("queue stop or deadline")
    def checked_read(root, name):
        check()
        value = read(root, name)
        check()
        return value
    finals=[]
    for root,role in ((pv40,'Pv40'),(pv41,'Pv41')):
        if checked_read(root,'manifest.json')['arm']!=role: raise ValueError('arm role')
        f=checked_read(root,'final.json'); status=checked_read(root,'final-status.json')
        if f['status']!='complete' or status['status']!='complete' or status['errors'] or status['owner_stop']:
            raise ValueError('clean final required')
        for label in ('best','terminal'):
            if [r['seed'] for r in f['results'][label]['episodes']]!=FINAL_SEEDS: raise ValueError('paired seeds')
        finals.append(f['results'])
    check()
    result=dict(description='Pv41 minus Pv40; descriptive coefficient comparison',
        best=paired(finals[1]['best']['episodes'],finals[0]['best']['episodes']),
        terminal=paired(finals[1]['terminal']['episodes'],finals[0]['terminal']['episodes']))
    check()
    json_write(destination,result)
    return result
