"""Capacity-aware local worker service. Cabbage leases one physical group at a time."""
from common import *
import asyncio,math,platform,resource,signal,sys,time

HOST=platform.node().split('.')[0]
RESERVE=2 if HOST=='cabbage' else 1
TICK=os.sysconf('SC_CLK_TCK')
children={}
leases=set()
def emit(obj):
    sys.stdout.buffer.write(pack(obj)+b'\n');sys.stdout.buffer.flush()
def capacity_limits():
    affinity=sorted(os.sched_getaffinity(0));cores=set()
    for cpu in affinity:
        top=Path('/sys/devices/system/cpu')/f'cpu{cpu}/topology'
        cores.add(((top/'physical_package_id').read_text().strip(),(top/'core_id').read_text().strip()))
    ceil=len(cores)
    cg=Path('/sys/fs/cgroup')/Path(Path('/proc/self/cgroup').read_text().split('::')[-1].strip()).relative_to('/')
    for folder in [cg,*cg.parents]:
        f=folder/'cpu.max'
        if f.is_file():
            quota,period=f.read_text().split()
            if quota!='max':ceil=min(ceil,int(int(quota)/int(period)))
    return affinity,len(cores),ceil
AFF,PHYS,LIMIT=capacity_limits()
def usage():
    total=0
    for line in Path('/proc/stat').read_text().splitlines():
        k,*values=line.split()
        if k.startswith('cpu') and k[3:].isdigit() and int(k[3:]) in AFF:
            v=list(map(int,values[:8]));total+=sum(v)-v[3]-v[4]
    reaped=resource.getrusage(resource.RUSAGE_CHILDREN);own=reaped.ru_utime+reaped.ru_stime
    for process in list(children.values()):
        try:
            stat=Path('/proc')/str(process.pid)/'stat'
            v=stat.read_text().rsplit(')',1)[1].split();own+=(float(v[11])+float(v[12])+float(v[13])+float(v[14]))/TICK
        except (FileNotFoundError,ProcessLookupError):pass
    mem=next(int(l.split()[1])/1024**2 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
    return time.monotonic(),total/TICK,own,mem
async def health():
    prev=usage()
    while True:
        await asyncio.sleep(2.0 if not leases else 5.)
        now=usage();dt=now[0]-prev[0]
        foreign=max(0.,(now[1]-prev[1]-max(0.,now[2]-prev[2]))/dt);prev=now
        cap=max(0,min(LIMIT-RESERVE-max(0,math.ceil(foreign-.40)),len(children)+int(max(0.,now[3]-4.)/1.5)))
        emit(dict(type='health',host=HOST,unix=time.time(),capacity=cap,logical_affinity=len(AFF),physical_cores=PHYS,
                  cpu_limit=LIMIT,reserved_physical_cores=RESERVE,external_equivalent_cores=round(foreign,2),
                  memory_available_GiB=round(now[3],2),active=len(leases)))
def signal_refusal(job,returncode):
    if returncode not in (-signal.SIGSEGV,-signal.SIGABRT,-signal.SIGFPE):return False
    g=job['group'];folder=ROOT/'checkpoints'/g['partition']/g['group_id'];active=folder/'active.json'
    if not active.exists():return False
    a=read(active);key=sha(pack(job))
    if a['job_sha256']!=key:return False
    v=next(v for v in g['members'] if v['id']==a['id'])
    dest=folder/(v['id']+'.json.gz')
    if dest.exists():return False
    result=dict(ok=False,reason='native backend signal',error=signal.Signals(-returncode).name,cause=None,
        id=v['id'],parameters=v['parameters'],variant=v.get('variant'),mode=g['mode'],mesh=g['mesh'],group_id=g['group_id'],
        stratum=g['stratum'],region=g['region'],partition=g['partition'],stage=job['stage'],started_unix=a['started_unix'],
        seconds=time.time()-a['started_unix'],max_rss_MiB=None,host=HOST,job_sha256=key,plan_sha256=job['plan_hash'],metadata_ref=g['regime'])
    atomic(dest,gzip.compress(pack(result),mtime=0));return True
async def one(job):
    gid=job['group']['group_id'];start=time.time()
    try:
        for _ in range(len(job['group']['members'])+1):
            proc=await asyncio.create_subprocess_exec(sys.executable,'-B',str(ROOT/'software/worker.py'),'run',
                stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
            children[gid]=proc
            out,err=await proc.communicate(pack(job));children.pop(gid,None)
            if err:
                folder=ROOT/'logs';folder.mkdir(exist_ok=True);(folder/(gid+'.log')).write_bytes(err[-10000:])
            if proc.returncode==0:
                result=json.loads(out);emit(dict(type='done',host=HOST,group_id=gid,wall_seconds=time.time()-start,result=result));return
            if not signal_refusal(job,proc.returncode):raise RuntimeError(str(proc.returncode)+' '+err.decode(errors='replace')[-2000:]+' '+out.decode(errors='replace')[-250:])
        raise RuntimeError('Member checkpoint recovery failed')
    except Exception as e:emit(dict(type='fault',host=HOST,group_id=gid,error=repr(e)))
    finally:leases.discard(gid);children.pop(gid,None)
async def main():
    reader=asyncio.StreamReader(limit=8*1024*1024)
    await asyncio.get_running_loop().connect_read_pipe(lambda:asyncio.StreamReaderProtocol(reader),sys.stdin)
    probe=asyncio.create_task(health());tasks=set()
    while line:=await reader.readline():
        cmd=json.loads(line)
        if cmd.get('type')=='stop':break
        job=cmd['job'];gid=job['group']['group_id']
        if gid in leases:continue
        leases.add(gid);t=asyncio.create_task(one(job));tasks.add(t);t.add_done_callback(tasks.discard)
    if tasks:await asyncio.gather(*tasks)
    probe.cancel()
if __name__=='__main__':asyncio.run(main())
