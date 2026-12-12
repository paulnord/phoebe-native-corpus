"""Freeze the stellar atmosphere tables needed for a representative optical/NIR panel."""
import concurrent.futures, gzip, hashlib, json, os, shutil, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BANDS=['Johnson:V','Johnson:U','Johnson:B','SDSS:g','SDSS:r','Cousins:I','GaiaDR3:BP','GaiaDR3:RP','TESS:T','Johnson:J']
def fetch(b):
    catalog=json.loads((ROOT/'inputs/passbands-catalog.json').read_text())['passbands_list'][b]
    content=sorted(y for y in catalog['content'] if not y.endswith(':ext') and y.split(':')[0] in ('ck2004','blackbody','tmap_sdO'))
    assert all(x+':Imu' in content for x in ('ck2004','tmap_sdO'))
    url='https://tables.phoebe-project.org/pbs/'+b+'/'+','.join(content)+'?phoebe_version=2.5.4&gzipped=false'
    path=ROOT/'tables'/(b.lower().replace(':','_')+'.fits')
    if not path.exists():
        tmp=path.with_suffix('.download')
        subprocess.run(['curl','--fail','--location','--silent','--show-error','--retry','3','--max-time','300',url,'-o',str(tmp)],check=True)
        with tmp.open('rb') as f:compressed=f.read(2)==b'\x1f\x8b'
        with (gzip.open if compressed else open)(tmp,'rb') as f,path.with_suffix('.tmp').open('wb') as o:
            assert f.read(6)==b'SIMPLE',b
            o.write(b'SIMPLE');shutil.copyfileobj(f,o)
        path.with_suffix('.tmp').replace(path);tmp.unlink()
    with path.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
    return b,dict(file=path.name,bytes=path.stat().st_size,sha256=sha,content=content,url=url,catalog_timestamp=catalog['timestamp'])
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(3) as ex: entries=dict(ex.map(fetch,BANDS[1:]))
    (ROOT/'inputs/table-manifest.json').write_text(json.dumps(entries,indent=2)+'\n')
