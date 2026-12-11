"""Cabbage-only dispatcher with immutable group leases and verified receipts."""
from common import *
set_env('ordinary')
import asyncio,csv,fcntl,math,platform,random,statistics,sys,time
from collections import Counter,defaultdict
import numpy as np
from science import coefficients,morphology,ORDERS

WORK=ROOT.parents[1]/'.sampling-v1.2.0'
RECEIPTS=WORK/'receipts'
JOURNAL=WORK/'journal'
NODE_DIR='/home/pnord/phoebe-corpus-compute/v1.2.0-batch'
def log(obj,name='events'):
    p=WORK/(name+'.jsonl')
    with p.open('ab') as f:f.write(pack({'unix':time.time(),**obj})+b'\n')
def paths(group):
    rel=Path(group['partition'])/(group['group_id']+'.json.gz')
    return RECEIPTS/rel,JOURNAL/rel.with_suffix('').with_suffix('.json')
def check(job,result):
    g=job['group'];expect=sha(pack(job))
    if result['job_sha256']!=expect or result['results_sha256']!=sha(pack(result['results'])):raise ValueError('Group checksum mismatch')
    assert [r['id'] for r in result['results']]==[v['id'] for v in g['members']]
    assert all(r['job_sha256']==expect and r['partition']==g['partition'] for r in result['results'])
    from worker import usability
    assert result['native_complete']==all(m['ok'] for m in result['results'])
    expected_usable,quality=usability(g,result['results'])
    assert result['complete']==expected_usable and result['quality']==quality
    for m in result['results']:
        if not m['ok']:continue
        row=m['row'];p=row['inputs']
        assert row['source_id']==m['id'] and row['split']['group_id']==g['group_id'] and row['split']['partition']==g['partition']
        assert row['physics_sha256']==DRIVERS[g['regime']] and row['table_sha256']==HASHES[g['regime']] and row['phoebe_version']=='2.5.4'
        assert not row['unknown'] and row['replay_ready'] and row['observation']['passband']=='Johnson:V'
        assert p['primary']['teff_K']==row['driver_parameters']['primary_teff'] and (p['donor'] is not None)==g['mode'].startswith('semi')
        for name,digest in [('phase','phase_sha256'),('flux','flux_sha256'),('flux_native_W_m2','native_flux_sha256')]:
            a=np.asarray(row[name],dtype='<f8')
            assert a.shape==(512,) and np.isfinite(a).all() and sha(a.tobytes())==row[digest]
        raw=np.array(row['flux_native_W_m2']);assert np.array_equal(raw/np.median(raw),row['flux'])
        assert np.array_equal(row['phase'],np.arange(512)/512-.5)
        if 'horizon' in row.get('native_auxiliary',{}):
            a=row['native_auxiliary'];assert sha(np.asarray(a['horizon'],'<f8').tobytes())==a['horizon_sha256']
def quantities(values):
    v=np.abs(values)
    return {'median':float(np.median(v)),'p95':float(np.quantile(v,.95)),'worst':float(np.max(v))} if len(v) else None
def pilot_report(entries,groups,eligible):
    results=[];morphs=[];hosts=defaultdict(list);counts=Counter();missing=0
    for e in entries:
        if e['stage']!='pilot':continue
        hosts[e['host']].append(e)
        for a in e['attempts']:counts['native_success' if a['ok'] else 'native_refusal']+=1
        if not e['complete']:continue
        counts['accepted_curves']+=len(e['attempts'])
        if e['partition']=='sealed_test':continue
        payload=json.loads(gzip.decompress(paths(groups[e['group_id']])[0].read_bytes()))
        for m in payload['results']:
            row=m['row'];_,co=coefficients(row);r=morphology(row,co)
            morphs.append(r);missing+=r['native'] is None
    for k in ORDERS:
        rs=[r['orders'][str(k)] for r in morphs]
        item=dict(harmonics=k,pooled_phase_rms=float(np.sqrt(np.mean([r['rms']**2 for r in rs]))),curve_rms=quantities([r['rms'] for r in rs]),max_absolute=quantities([r['max_absolute'] for r in rs]))
        for which in ('primary','secondary'):
            es=[r[which] for r in rs if which in r]
            item[which]=dict(missed=sum(r['missed'] for r in es),invented=sum(r['invented'] for r in es),
                depth_abs_error=quantities([r['depth_error'] for r in es]),width_abs_error_cycles=quantities([r['width_error_cycles'] for r in es if r['width_error_cycles'] is not None]),
                timing_abs_error_cycles=quantities([r['timing_error_cycles'] for r in es if r['timing_error_cycles'] is not None]))
        results.append(item)
    atomic(ROOT/'reports/pilot-morphology.jsonl.gz',gzip.compress(b''.join(pack(m)+b'\n' for m in morphs),mtime=0))
    write(ROOT/'reports/pilot-fft.json',dict(counts=counts,nonsealed_rows=len(morphs),horizon_missing=missing,orders=results))
    host_report={}
    for h,vals in hosts.items():
        m=[a for e in vals for a in e['attempts']];wall=max(e['received'] for e in vals)-min(e['leased'] for e in vals)
        ok=sum(len(e['attempts']) for e in vals if e['complete'])
        host_report[h]=dict(successes=ok,attempts=len(m),native_refusals=sum(not a['ok'] for a in m),wall_s=wall,successes_per_minute=60*ok/wall,
            seconds_per_attempt=quantities([a['seconds'] for a in m]),worker_peak_rss_MiB=max((a['max_rss_MiB'] or 0) for a in m))
    write(ROOT/'reports/pilot-hosts.json',host_report)
    write(ROOT/'reports/pilot-gate.json',dict(passed=True,eligible_hosts=eligible,host_parity_verified=True,all_checkpoint_hashes_verified=True,
        nonsealed_curves_characterized=len(morphs),sealed_curves_used_for_selection=0,orders_considered=ORDERS,order_selected=None,unix=time.time()))
class Coordinator:
    def __init__(self):
        self.plan=read(ROOT/'plan/freeze.json');self.digest=filehash(ROOT/'plan/freeze.json')
        assert self.plan['candidate_file_sha256']==filehash(ROOT/'plan/candidates.jsonl.gz')
        with gzip.open(ROOT/'plan/candidates.jsonl.gz','rt') as f:self.groups={g['group_id']:g for l in f if (g:=json.loads(l))}
        self.queues=defaultdict(list)
        for g in self.groups.values():
            self.queues[g['stratum']].append(g)
        self.eligible=read(ROOT/'parity/summary.json')['passed'];self.spec=self.plan['strata']
        self.entries={};self.finished=set();self.pending={};self.nodes={};self.credit={};self.disconnected=set();self.tries=Counter()
        self.hold=Counter();self.accepted=Counter();self.used=Counter();self.queue=asyncio.Queue();self.rot=0;self.position=Counter()
        self.stage='production' if (ROOT/'reports/pilot-gate.json').is_file() else 'pilot'
        for f in JOURNAL.glob('*/*.json'):
            e=read(f);g=self.groups[e['group_id']];raw=paths(g)[0]
            if not raw.exists() or filehash(raw)!=e['receipt_sha256']:raise RuntimeError('Broken prior receipt '+str(raw))
            self.account(e)
        self.recover={};self.special={}
        for f in (WORK/'leases').glob('*/*.json'):
            lease=read(f);gid=lease['group_id']
            if gid not in self.finished:
                g=self.groups[gid];self.recover[gid]=lease;self.hold[g['stratum']]+=g['group_size']
        pilotfile=ROOT/'plan/somerville-profile-pilot.json'
        self.profile_ids=set(read(pilotfile)['groups']) if pilotfile.exists() else set()
        for gid in sorted(self.profile_ids-self.finished-set(self.recover)):
            g=self.groups[gid];self.special[gid]=g;self.hold[g['stratum']]+=g['group_size']
    def account(self,e):
        gid=e['group_id']
        if gid in self.finished:return
        self.entries[gid]=e;self.finished.add(gid);s=e['stratum'];self.used[s]+=len(e['attempts'])
        if e['complete']:self.accepted[s]+=len(e['attempts'])
    def target(self,key):
        return self.spec[key]['pilot' if self.stage=='pilot' else 'target']
    def next_group(self):
        keys=list(self.spec);count=len(keys)
        for _ in range(count):
            s=keys[self.rot%count];self.rot+=1;v=self.spec[s];size=v['group_size']
            if self.accepted[s]+self.hold[s]+size>self.target(s) or self.used[s]+self.hold[s]+size>v['max_native_attempts']:continue
            q=self.queues[s];i=self.position[s]
            while i<len(q) and (q[i]['group_id'] in self.finished or q[i]['group_id'] in self.pending or q[i]['group_id'] in self.recover or q[i]['group_id'] in self.special):i+=1
            self.position[s]=i
            if i<len(q):return q[i]
        return None
    async def reader(self,host,proc):
        while line:=await proc.stdout.readline():
            try:await self.queue.put(json.loads(line))
            except ValueError:await self.queue.put(dict(type='noise',host=host,text=line.decode(errors='replace')[-300:]))
        await self.queue.put(dict(type='lost',host=host,returncode=await proc.wait()))
    async def connect(self,h):
        py='/home/pnord/phoebe-corpus-compute/v1.1.0/runtime/.venv/bin/python' if h=='somerville' else '/home/pnord/scratch/sz-her-native-pQYptUBk/.venv/bin/python'
        cmd=['nice','-n','12',py,'-B',NODE_DIR+'/software/node.py']
        if h!='cabbage':cmd=['ssh','-o','BatchMode=yes','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3',h]+cmd
        f=(WORK/(h+'-node-errors.log')).open('ab')
        proc=await asyncio.create_subprocess_exec(*cmd,stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=f,limit=8*1024*1024)
        self.nodes[h]=proc;self.credit[h]=0;asyncio.create_task(self.reader(h,proc));self.disconnected.discard(h)
    async def send(self,h,cmd):
        proc=self.nodes[h];proc.stdin.write(pack(cmd)+b'\n');await proc.stdin.drain()
    async def dispatch(self):
        order=sorted(self.nodes,key=lambda h:sum(p['host']==h for p in self.pending.values()))
        made=True
        while made:
            made=False
            for h in order:
                if h in self.disconnected or sum(p['host']==h for p in self.pending.values())>=self.credit[h]:continue
                if self.profile_ids and h=='somerville' and not (ROOT/'reports/somerville-profile-gate.json').exists():
                    if self.profile_ids.issubset(self.finished):
                        ok=sum(len(self.entries[k]['attempts']) for k in self.profile_ids if self.entries[k]['complete'])
                        if not ok:raise RuntimeError('Qualified host produced no successful profile pilot examples')
                        pilot_report(self.entries.values(),self.groups,self.eligible)
                        write(ROOT/'reports/somerville-profile-gate.json',dict(passed=True,accepted=ok,all_group_receipts_verified=True,unix=time.time()))
                    elif not self.special and not any(v['host']==h for v in self.recover.values()):continue
                restore=next((v for v in self.recover.values() if v['host']==h),None)
                if restore:
                    gid=restore['group_id'];g=self.groups[gid];self.recover.pop(gid);stage=restore['stage'];held=True
                elif h=='somerville' and self.special:
                    gid=next(iter(self.special));g=self.special.pop(gid);stage='pilot';held=True
                else:
                    g=self.next_group()
                    if g is None:continue
                    gid=g['group_id'];stage=self.stage;held=False
                job=dict(group=g,stage=stage,plan_hash=self.digest)
                leasepath=WORK/'leases'/g['partition']/(gid+'.json')
                lease=read(leasepath) if leasepath.exists() else dict(stage=stage,first_leased=time.time())
                assert lease['stage']==stage
                entry=dict(host=h,group_id=gid,stage=stage,first_leased=lease['first_leased'],started=time.time(),job_sha256=sha(pack(job)))
                write(leasepath,entry);self.pending[gid]=entry
                if not held:self.hold[g['stratum']]+=g['group_size']
                await self.send(h,dict(type='task',job=job));made=True
    def received(self,msg):
        gid=msg['group_id'];g=self.groups[gid]
        if gid in self.finished:return
        task=self.pending[gid];job=dict(group=g,stage=task['stage'],plan_hash=self.digest);result=msg['result']
        assert result['host']==msg['host'] and msg['host'] in self.eligible
        check(job,result);dest,journal=paths(g);serialized=gzip.compress(pack(result),compresslevel=3,mtime=0)
        atomic(dest,serialized)
        e=dict(group_id=gid,stratum=g['stratum'],partition=g['partition'],stage=task['stage'],leased=task['first_leased'],received=time.time(),
               host=msg['host'],complete=result['complete'],receipt_sha256=sha(serialized),wall_seconds=msg['wall_seconds'],
               attempts=[{k:a.get(k) for k in ('id','ok','reason','seconds','max_rss_MiB','started_unix')} for a in result['results']])
        e['quality_reason']=result['quality']['reason']
        write(journal,e);self.account(e);self.pending.pop(gid);self.hold[g['stratum']]-=g['group_size']
    def status(self):
        write(WORK/'status.json',dict(stage=self.stage,completed=sum(self.accepted.values()),attempts=sum(self.used.values()),pending=len(self.pending),
             accepted_by_stratum=dict(self.accepted),attempts_by_stratum=dict(self.used),capacity=self.credit,excluded=list(self.disconnected),unix=time.time()))
    async def run(self):
        for h in self.eligible:await self.connect(h)
        have=set();start=time.monotonic();last=0
        while True:
            if have==set(self.eligible) or time.monotonic()-start>12:
                await self.dispatch()
                if not self.pending and not self.recover and not self.special and self.next_group() is None:
                    self.status()
                    if self.stage=='pilot':
                        if not self.entries:raise RuntimeError('Empty pilot')
                        for stratum,spec in self.spec.items():
                            if self.accepted[stratum]!=spec['pilot']:
                                raise RuntimeError('Targeted pilot shortfall in '+stratum)
                        pilot_report(self.entries.values(),self.groups,self.eligible);self.stage='production';log(dict(event='production gate passed'));continue
                    break
            try:msg=await asyncio.wait_for(self.queue.get(),timeout=3)
            except asyncio.TimeoutError:msg={}
            h=msg.get('host');typ=msg.get('type')
            if typ=='health':
                self.credit[h]=msg['capacity'];have.add(h);log(msg,'capacity')
            elif typ=='done':self.received(msg)
            elif typ=='fault':
                log(msg,'infrastructure');raise RuntimeError('Host infrastructure fault: '+json.dumps(msg))
            elif typ=='lost':
                self.credit[h]=0;self.disconnected.add(h);self.tries[h]+=1;log(msg)
                log(msg,'infrastructure')
                for gid,p in list(self.pending.items()):
                    if p['host']==h:
                        self.recover[gid]=self.pending.pop(gid)
                if self.tries[h]<=3:await self.connect(h)
                elif any(p['host']==h for p in self.recover.values()):
                    raise RuntimeError('Recover same-host member checkpoints before replacing a leased group: '+h)
                if self.disconnected==set(self.eligible):raise RuntimeError('All host connections lost')
            elif typ=='noise':log(msg)
            if time.monotonic()-last>5:self.status();last=time.monotonic()
        for h in self.nodes:
            if h not in self.disconnected:await self.send(h,{'type':'stop'})
        self.status();write(WORK/'finished.json',dict(unix=time.time(),accepted=self.accepted,attempts=self.used))
if __name__=='__main__':
    WORK.mkdir(exist_ok=True)
    with (WORK/'coordinator.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);asyncio.run(Coordinator().run())
