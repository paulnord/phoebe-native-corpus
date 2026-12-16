import csv,gzip,json,sys,os,hashlib
from pathlib import Path
from collections import Counter
old=Path(os.environ.get('MB_BATCH','../multiband-10k-20261211'))
def source():
    refs={}
    for part in ('train','development'):
        for rec in csv.DictReader(gzip.open(old/'index'/f'{part}.csv.gz','rt')):
            if rec['passband']=='Johnson:V':refs[rec['protected_group']]=rec
    assert len(refs)==10000
    groups={}
    for path in sorted((old/'sampling').rglob('*.jsonl.gz')):
        if not path.name.startswith(('train_', 'development_')):continue
        for line in gzip.open(path,'rt'):
            g=json.loads(line)
            key=g['group_id']
            if key not in refs:continue
            assert key not in groups and refs[key]['protected_split']==g['partition'] and len(g['members'])==1
            groups[key]=g
    assert len(groups)==len(refs),(len(groups),len(refs))
    return refs,groups
def strata(g):
    return g['region']+'/'+g['members'][0]['parameters'].get('hot_atmosphere','ordinary')
if __name__=='__main__':
    refs,groups=source()
    print(Counter(strata(g) for g in groups.values()))
    selected={}
    for g in groups.values():
        if g['partition']=='train':selected.setdefault(strata(g),g)
    assert len(selected)==9
    Path('inputs/pilot.json').write_text(json.dumps(selected,indent=2))
