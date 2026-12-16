"""Dispatch the exact parent IDs to persistent one-core PHOEBE workers, with atomic checkpointing."""
import threading,queue,random,traceback
from pilot import *
from collections import deque
from datetime import datetime,timezone
now=lambda:datetime.now(timezone.utc).isoformat(timespec='seconds')
root=Path('checkpoint')
root.mkdir(exist_ok=True)
report=Path('status.json')
assert json.load(open('inputs/pilot-check.json'))['passed']
_,gs=source()
bands=list(json.load(open('inputs/table-manifest.json')))
checks=json.load(open('inputs/pilot-check.json'))
assert checks['passbands']==bands and checks['settings_per_host']==9
manifest=json.load(open('inputs/table-manifest.json'))
assert all(all(r['sha256_table'][b]==manifest[b]['sha256'] for b in bands) for r in checks['checks'])
roles=Counter()
pending={k:deque() for k in ('ordinary','hot')}
finished=Counter()
byhost=Counter()
refused=Counter()
retries=Counter()
since=time.monotonic()
guard=threading.Lock()
def commit(path,data):
    t=path.with_suffix('.tmp')
    t.write_bytes(data)
    t.replace(path)
def validate(g,raw):
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        meta=json.loads(z['metadata'].item())
        a=z['flux_native_W_m2']
        assert np.array_equal(z['phase'],np.arange(512)/512-.5)
        assert a.shape==(len(bands),512) and (a>0).all() and np.isfinite(a).all()
        assert np.array_equal(np.median(a,axis=1),z['normalization_native_W_m2'])
        assert meta['group_id']==g['group_id'] and meta['partition']==g['partition']
        assert meta['neighborhood_id']==g['neighborhood_id'] and meta['driver_parameters']==g['members'][0]['parameters']
        assert meta['passbands']==bands
        assert all(meta['table_sha256'][b]==manifest[b]['sha256'] for b in bands)
        assert meta['observation']['intensity_weighting_by_band']=={name:('photon' if name=='INTWFC:i' else 'energy') for name in bands}
        assert meta['observation']['phase_zero']=='t0_supconj'
        return meta['host']
def priority(g):
    p=g['members'][0]['parameters']
    return (int(p['irradiation'] and p['eccentricity']>0 and p['distortion']),int(p['eccentricity']>0 and p['distortion']),int(p['irradiation']),hashlib.sha256(g['group_id'].encode()).hexdigest())
for g in sorted(gs.values(),key=priority,reverse=True):
    key=g['group_id']
    file=root/(key+'.npz')
    if file.exists():
        byhost[validate(g,file.read_bytes())]+=1
        finished[strata(g)]+=1
    elif (root/(key+'.failure.json')).exists():refused[strata(g)]+=1
    else:pending[g['regime']].append(g)
before=sum(finished.values())
print(now(),'Resume',before,{k:len(a) for k,a in pending.items()},flush=True)
def status(state):
    count=sum(finished.values())
    elapsed=time.monotonic()-since
    commit(report,json.dumps(dict(state=state,utc=now(),elapsed_seconds=round(elapsed),complete=count,total=len(gs),
        hosts=byhost,regimes=finished,failures=refused,infrastructure_retries=sum(retries.values()),running=roles,per_minute=round(60*(count-before)/max(1,elapsed),2)),indent=2).encode())
def runworker(h,i):
    time.sleep(i*.58)
    proc=None
    current=None
    log=Path('logs')/f'{h}-{i}.log'
    def close():
        nonlocal proc,current
        if proc:
            try:
                proc.stdin.close()
                proc.wait(timeout=12)
            except Exception:proc.kill()
            proc=None
        current=None
    try:
        with log.open('a') as err:
            while True:
                with guard:
                    mode=current if current and pending[current] else ('hot' if (i%5==0 and pending['hot']) or not pending['ordinary'] else 'ordinary')
                    if not pending[mode]:break
                    g=pending[mode].popleft()
                    roles[mode]+=1
                key=g['group_id']
                try:
                    if current!=mode:
                        close()
                        proc=subprocess.Popen(command(h,mode,'joint'),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1)
                        current=mode
                    print(now(),key,file=err,flush=True)
                    proc.stdin.write(json.dumps(g)+'\n');proc.stdin.flush()
                    while True:
                        line=proc.stdout.readline()
                        if not line:raise RuntimeError('native worker exited')
                        if line.startswith('PANEL '):break
                    response=json.loads(line[6:])
                    assert response['group_id']==key
                    if response['ok']:
                        raw=base64.b64decode(response.pop('payload'),validate=True)
                        assert validate(g,raw)==h
                        commit(root/(key+'.npz'),raw)
                        with guard:
                            finished[strata(g)]+=1
                            byhost[h]+=1
                    else:
                        print('NATIVE REFUSAL',now(),h,key,response,flush=True)
                        commit(root/(key+'.failure.json'),json.dumps(dict(response,host=h,passbands=bands,inputs=g),indent=2).encode())
                        with guard:refused[strata(g)]+=1
                except Exception as exc:
                    traceback.print_exc(file=err)
                    print('RETRY',now(),h,i,key,str(exc),flush=True)
                    close()
                    with guard:
                        retries[key]+=1
                        if retries[key]>5:raise
                        pending[mode].appendleft(g)
                    time.sleep(min(3+retries[key]*2,20))
                finally:
                    with guard:roles[mode]-=1
    finally:close()
if __name__=='__main__':
    slots={h:v['workers'] for h,v in json.load(open('capacity.json')).items()}
    with cf.ThreadPoolExecutor(sum(slots.values())) as ex:
        tasks=[ex.submit(runworker,h,i) for h in hosts for i in range(slots[h])]
        while True:
            done,unfinished=cf.wait(tasks,timeout=10)
            with guard:status('computing')
            if not unfinished:break
        for f in tasks:f.result()
    assert sum(finished.values())+sum(refused.values())==len(gs)
    status('complete' if not refused else 'needs individual checks')
    print(now(),report.read_text())
