"""Allocate one-core hot panels from the four-host allocation, with atomic receipts."""
import concurrent.futures as cf,subprocess,os,time,shlex,json,sys,base64,hashlib,shutil
from pathlib import Path
import numpy as np
def read(path):return json.loads(Path(path).read_bytes())
def put(path,v):
    p=Path(path)
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(v,indent=2)+'\n')
    tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
hosts=['cabbage','ada','boole','somerville']
design=read('inputs/design.json')
common=read('inputs/common.json')
tables=read('inputs/tables.json')
def cmd(h):
    py=str(Path.home()/('phoebe-corpus-compute/v1.1.0/runtime/.venv/bin/python' if h=='somerville' else 'scratch/sz-her-native-pQYptUBk/.venv/bin/python'))
    c=['nice','-n','10',py,str(Path.cwd()/'worker/native.py')]
    return c if h=='cabbage' else ['ssh','-T','-oBatchMode=yes','-oConnectTimeout=20',h,shlex.join(c)]
def check(f,row):
    with np.load(f,allow_pickle=False) as z:
        m=json.loads(str(z['metadata']))
        assert m['group_id']==row['id'] and m['partition']==row['partition']
        assert all(m['parameters'][k]==v for k,v in row['parameters'].items())
        assert m['bands']==row.get('bands',list(tables)) and m['phase_zero']=='t0_supconj'
        assert np.array_equal(z['phase'],np.arange(512)/512-.5)
        raw=z['flux_native_W_m2']
        assert raw.shape==(len(m['bands']),512) and np.isfinite(raw).all() and np.min(raw)>0
        return raw
def one(host,row,file,pending=None):
    if file.exists(): check(file,row);return True
    rejected=file.with_suffix('.failure.json')
    if rejected.exists():return False
    if pending:
        data=Path(pending).read_text()
    else:
        with open('logs/'+file.stem+'.log','w') as log:
            r=subprocess.run(cmd(host),input=json.dumps(row)+'\n',text=True,capture_output=False,stdout=subprocess.PIPE,stderr=log,check=True,timeout=1800)
        data=r.stdout
    panel,=[json.loads(l[6:]) for l in data.splitlines() if l.startswith('PANEL ')]
    if not panel['ok']:
        put(rejected,dict(panel,host=host,setting=row))
        print('Failure',file.stem,host,panel['reason'][:240],flush=True)
        return False
    tmp=file.with_suffix('.tmp')
    tmp.write_bytes(base64.b64decode(panel.pop('payload'),validate=True))
    check(tmp,row)
    tmp.replace(file)
    return True
def pilot():
    files={h:Path('pilot')/(h+'.npz') for h in hosts}
    for h,f in files.items():
        assert one(h,common,f,'pilot/'+h+'.output')
        with np.load(f) as z:assert json.loads(str(z['metadata']))['host']==h
    base=check(files['cabbage'],common)
    err={h:dict(zip(tables,np.abs(check(f,common)/base-1).max(axis=1).tolist())) for h,f in files.items()}
    assert max(max(x.values()) for x in err.values())<1e-8
    put('inputs/pilot.json',dict(checksums={h:sha(f) for h,f in files.items()},max_relative_error=err))
    path=Path('checkpoint')/(common['id']+'.npz')
    if not path.exists():shutil.copy(files['cabbage'],path)
    print('Common case passed',flush=True)
def dispatch(stage):
    subprocess.run(['sha256sum','-c','design.sha256'],check=True)
    if stage=='test':
        lock=read('freeze.json')
        for f,h in lock['files'].items():assert sha(f)==h,f
    elif stage!='native_grid':assert not Path('freeze.json').exists() and stage=='prepare'
    assert Path('inputs/pilot.json').exists()
    rows=[row for row in design if (row['partition']=='test')==(stage=='test')]
    files={r['id']:Path('checkpoint')/(r['id']+'.npz') for r in rows}
    pending=[]
    for row in rows:
        f=files[row['id']]
        if f.exists():check(f,row)
        elif not f.with_suffix('.failure.json').exists():pending.append(row)
    caps=read('inputs/allocation.json')
    avail=[h for i in range(16) for h in hosts if i<caps[h]]
    assert set(avail)==set(hosts)
    started=time.time()
    jobs={}
    with cf.ThreadPoolExecutor(len(avail)) as ex:
        while pending or jobs:
            while pending and avail:
                h=avail.pop(0)
                row=pending.pop(0)
                jobs[ex.submit(one,h,row,files[row['id']])]=(h,row)
                time.sleep(.08)
            done,_=cf.wait(jobs,return_when=cf.FIRST_COMPLETED)
            for job in done:
                h,row=jobs.pop(job)
                job.result()
                avail.append(h)
            print(stage,'completed',len(rows)-len(jobs)-len(pending),len(rows),'elapsed',round(time.time()-started),'remaining',len(jobs)+len(pending),flush=True)
    put(stage+'-receipts.json',{k:sha(v) if v.exists() else read(v.with_suffix('.failure.json')) for k,v in files.items()})
if __name__=='__main__':
    if sys.argv[1]=='pilot':pilot()
    else:dispatch(sys.argv[1])
