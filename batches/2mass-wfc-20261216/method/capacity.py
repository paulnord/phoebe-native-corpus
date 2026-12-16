"""Allocate single-core workers by currently available CPU, quota and memory, leaving headroom for the controller."""
import subprocess,json,sys,time
from pathlib import Path
import concurrent.futures as cf
code="""import os,json
from pathlib import Path
def limit(resource):
    f=Path('/sys/fs/cgroup/'+resource)
    return f.read_text().strip() if f.exists() else 'max'
cpu=len(os.sched_getaffinity(0))
quota=limit('cpu.max').split()
if quota[0]!='max':cpu=min(cpu,max(1,int(quota[0])//int(quota[1])))
ram=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))/2**20
if limit('memory.max')!='max':ram=min(ram,(int(limit('memory.max'))-int(limit('memory.current')))/2**30)
print(json.dumps(dict(cpu=cpu,available_gib=ram,load=os.getloadavg()[0])))"""
def capacity(host):
    args=['python3','-'] if host=='cabbage' else ['ssh','-T','-oBatchMode=yes',host,'python3 -']
    raw=json.loads(subprocess.check_output(args,input=code,text=True))
    reserve={'cabbage':5,'ada':1,'boole':1,'somerville':4}[host]
    raw['workers']=min(raw['cpu']-reserve-int(raw['load']),int((raw['available_gib']-6)//1.8))
    if Path('inputs/ou5-active').exists() and not Path('status.json').exists():
        raw['local_ou5_workers']=max(1,raw['workers']//6)
        raw['workers']-=raw['local_ou5_workers']
    assert raw['workers']>=1,raw
    return host,raw
with cf.ThreadPoolExecutor(4) as ex:
    d=dict(ex.map(capacity,['cabbage','ada','boole','somerville']))
Path('capacity.json').write_text(json.dumps(d,indent=2))
print(d,flush=True)
