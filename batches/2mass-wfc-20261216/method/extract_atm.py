"""Extract regular model files from a complete, SHA-256 verified PHOEBE archive."""
from pathlib import Path
import os,sys,time,hashlib,json,subprocess,tarfile,shutil,re
root=Path(__file__).resolve().parent
kind=sys.argv[1]
folder=root/'archives'/kind
expected={'ck2004':('6ec84a0c38dc6c2a145cd58e332feee8b4bb5713d79ba31a468e632813ba0f97',3800),'tmap_sdO':('a064580b5117f68962338e01c5fbf1926191c5bdba0f55cb2575403c776a6b60',870)}
sha,count=expected[kind]
assert json.loads((folder/'verified.json').read_text())['sha256']==sha
dest=root/'spectra'/kind
dest.mkdir(parents=True,exist_ok=True)
if (dest/'extracted.json').exists():
    assert json.loads((dest/'extracted.json').read_text())['sha256']==sha
    sys.exit(0)
assert shutil.disk_usage(dest).free>145*1024**3
chunks=sorted(folder.glob('*.part'))
cat=subprocess.Popen(['cat',*map(str,chunks)],stdout=subprocess.PIPE)
stream=subprocess.Popen(['pigz','-dc','-p','2'],stdin=cat.stdout,stdout=subprocess.PIPE)
cat.stdout.close()
files={}
try:
    with tarfile.open(mode='r|',fileobj=stream.stdout,bufsize=2**20) as archive:
        for member in archive:
            if not member.isfile():continue
            name=Path(member.name).name
            if name.startswith('.'):continue
            assert name not in files and member.name.split('/')[-2]==kind and member.size<100000000
            assert re.fullmatch(r'T\d+G\d+(?:A-|[MP])\d+\.fits',name) or name=='wavelengths.npy',name
            path=dest/name
            files[name]=member.size
            if path.exists() and path.stat().st_size==member.size:continue
            with archive.extractfile(member) as src,path.with_suffix('.part').open('wb') as out:shutil.copyfileobj(src,out,1024**2)
            assert path.with_suffix('.part').stat().st_size==member.size
            path.with_suffix('.part').replace(path)
            if len(files)%250==0: print(kind,len(files),flush=True)
    while stream.stdout.read(2**20):pass
    assert not stream.wait() and not cat.wait()
finally:
    for p in (stream,cat):
        if p.poll() is None:p.kill()
assert sum(f.endswith('.fits') for f in files)==count
if kind=='tmap_sdO':assert 'wavelengths.npy' in files
(dest/'extracted.json').write_text(json.dumps(dict(sha256=sha,entries=files)))
print('complete',kind,len(files),flush=True)
