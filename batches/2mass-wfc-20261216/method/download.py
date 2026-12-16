"""Download the two PHOEBE atmosphere grids in resumable ranges and check published file identities."""
import concurrent.futures as cf,hashlib,json,subprocess,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
meta={"ck2004":("ck2004.tgz",33344695721,"668d817b-7c37fada9","6ec84a0c38dc6c2a145cd58e332feee8b4bb5713d79ba31a468e632813ba0f97"),
      "tmap_sdO":("tmap_sdO.tar.gz",10684427055,"671a67bf-27cd76b2f","a064580b5117f68962338e01c5fbf1926191c5bdba0f55cb2575403c776a6b60")}
atm=sys.argv[1]
file,size,tag,sha=meta[atm]
url='https://phoebe-project.org/static/atms/'+file
dest=ROOT/'archives'/atm
dest.mkdir(exist_ok=True,parents=True)
step=32*1024**2
parts=list(range(0,size,step))
def get(a):
    b=min(a+step,size)-1
    f=dest/f'{a:013d}.part'
    if f.exists() and f.stat().st_size==b-a+1:return f
    temp=f.with_suffix('.incoming')
    for i in range(12):
        cmd=['curl','-fsSL','--connect-timeout','20','--max-time','750','--header',f'If-Match: "{tag}"','-r',f'{a}-{b}',url,'-o',str(temp),'-w','%{http_code}']
        proc=subprocess.run(cmd,capture_output=True,text=True)
        if proc.returncode==0 and proc.stdout=='206' and temp.stat().st_size==b-a+1:
            temp.replace(f);return f
        print('retry',a,proc.stdout,proc.stderr,flush=True)
        time.sleep(min(3*2**i,90))
    raise RuntimeError(a)
t=time.monotonic()
d=hashlib.sha256()
with cf.ThreadPoolExecutor(int(sys.argv[2])) as ex:
    for start,f in zip(parts,ex.map(get,parts)):
        with f.open('rb') as stream:
            while data:=stream.read(2**20):d.update(data)
        n=start+f.stat().st_size
        print(f'{atm} {n}/{size} {100*n/size:.2f}% {n/max(1,time.monotonic()-t)/1e6:.2f} MB/s',flush=True)
assert d.hexdigest()==sha
(dest/'verified.json').write_text(json.dumps(dict(url=url,size=size,sha256=sha,etag=tag)))
print('SHA verified',sha,flush=True)
