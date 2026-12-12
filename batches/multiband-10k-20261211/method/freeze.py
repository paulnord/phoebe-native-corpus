"""Generate independent scrambled Sobol binary settings in the preceding release's envelopes."""
import csv,gzip,sys, pathlib, hashlib,json,collections,math,os
from pathlib import Path
RUN=Path(__file__).resolve().parents[1]
archive=RUN/'inputs/corpus'
expansion=archive/'batches/v1.2.0-batch/expansion'
sys.path.insert(0,str(expansion/'software'))
import design as d
import numpy as np
from scipy.stats import qmc
from collections import defaultdict,Counter
SEED=2026121110
inputs=[archive/'manifests/curves.csv.gz',expansion.parent/'manifests/parameters.csv.gz']
roles=defaultdict(set); vectors=defaultdict(list); groups=Counter()
for path in inputs:
    with gzip.open(path,'rt') as f:
        for r in csv.DictReader(f):
            mode='semi_'+r['donor'] if r['donor'] else r['geometry']
            vals=[float(r[k]) for k in ('period_d','q_M2_over_M1','M1_Msun','T1_K','T2_K','R1_over_a','R2_over_a','eccentricity')]
            role=r['partition']
            if r.get('cross_partition_lineage','').lower()=='true' or r.get('cross_split_group','').lower()=='true':role='protected'
            vectors[(mode,role)].append(np.r_[np.log(vals[:7])/d.SCALES,vals[7]/.055]);groups[path.name]+=1
            if r['neighborhood_id']:roles[r['neighborhood_id']].add(role)
old={k:d.Near(v) for k,v in vectors.items()}
fresh=defaultdict(d.Near)
def cell_role(c):
    if c in roles:return next(iter(roles[c])) if len(roles[c])==1 else 'protected'
    h=d.seed('partition',c)%100
    return 'diagnostic' if h<4 else 'sealed_test' if h<22 else 'development' if h<47 else 'train'
regions=(*d.TARGETED,*d.BROAD)
specs={}
stages=Counter()
initial=RUN/'inputs/plan'
wave=int(sys.argv[1]) if len(sys.argv)>1 else 0
folder=initial if wave==0 else RUN/'inputs'/f'reserve-{wave:02d}'
folder.mkdir(exist_ok=True)
missing={}
if wave:
    progress=json.loads((RUN/'wave-complete.json').read_bytes())
    missing={k:max(0,v['goal']-v['ok']) for k,v in progress['strata'].items()}
    for earlier in [initial]+sorted(p for p in (RUN/'inputs').glob('reserve-*') if p<folder):
        if not (earlier/'freeze.json').is_file():raise RuntimeError('Incomplete preceding reserve')
        for prior in sorted(earlier.glob('*.jsonl')):
            for line in prior.open():
                g=json.loads(line);x=d.metric(g['members'][0]['parameters'],*g['proposed_radii_over_a'])
                fresh[g['mode'],g['partition']].add(x)

for split in ['development','train']:
    for region in regions:
        name=split+'_'+region
        target=(1250 if region in d.TARGETED else 1500)*(1 if split=='development' else 4)//5
        want=target*2 if not wave else max(12,missing[name]*4)
        if wave and not missing[name]:continue
        seed=int.from_bytes(hashlib.sha256((f'{SEED}/{name}' if not wave else f'{SEED}/{name}/additional/{wave}').encode()).digest()[:4],'big')
        rng=qmc.Sobol(d=30,scramble=True,seed=seed)
        good=draw=0
        counters=Counter()
        with (folder/(name+'.tmp')).open('w') as out:
            while good<want and draw<262144:
                for u in rng.random(256):
                    draw+=1
                    try:
                        p,g=d.proposal(region,u);mode=g['mode'];cell=d.neighborhood(mode,p)
                        if cell_role(cell)!=split:raise d.Rejected('cell role','')
                        x=d.metric(p,*g['proposed_radii_over_a'])
                        if any(t.distance(x)<=(.03 if role==split else 1.) for (md,role),t in old.items() if md==mode):raise d.Rejected('archive neighbor','')
                        if any(t.distance(x)<=(.15 if role==split else 1.) for (md,role),t in fresh.items() if md==mode):raise d.Rejected('new neighbor','')
                        arr=d.variants(p,g,region,u);v=arr[min(int(u[29]*len(arr)),len(arr)-1)]
                    except d.Rejected as e:counters[e.reason]+=1;continue
                    except (ArithmeticError,ValueError,RuntimeError) as e:counters['invalid geometry']+=1;continue
                    gid=f'mb10k-{name}-{good:05d}' if not wave else f'mb10k-r{wave:02d}-{name}-{good:05d}'
                    v['id']=gid
                    g.update(group_size=1,group_id=gid,partition=split,stratum=split+'/'+region,region=region,sequence=good,sobol_index=draw-1,neighborhood_id=cell,members=[v])
                    out.write(d.pack(g).decode()+'\n');fresh[mode,split].add(x);good+=1
                    if good==want:break
        os.replace(folder/(name+'.tmp'),folder/(name+'.jsonl'))
        specs[name]=dict(target=target,candidates=good,draws=draw,seed=seed,rejections=counters)
        print(name,specs[name],flush=True)
        if good<(target if not wave else min(12,want)):raise RuntimeError('Insufficient eligible candidates: '+name)
d.write(folder/'freeze.json',dict(seed=SEED,wave=wave,strata=specs,base_revision='025ceb9ba5ae3dd75df7f15bdc7f09eaa7f976f7',archive_rows=groups,source_indexes={str(p.relative_to(archive)):d.filehash(p) for p in inputs},candidate_sha256={p.name:d.filehash(p) for p in sorted(folder.glob('*.jsonl'))},sampling='Scrambled Sobol over v1.2.0 regional envelopes. Existing neighborhood roles preserved. Same eight-dimensional Chebyshev metric as v1.2.0, >1 across archive/new splits, >0.03 to same-split archive and >0.15 to same-split new designs. Each band shares its parent and protected partition.'))
