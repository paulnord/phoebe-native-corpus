"""Package validated whole systems and produce the matching four-model FFT cohorts."""
import collections,csv,gzip,hashlib,io,json,os,shutil,sys,tempfile
from pathlib import Path
from common import ROOT,read,write,pack,atomic,filehash,sha
from tables import BANDS
from publish import PREFIX,checksum_files
from features import encode,layout
from target_layout import conventions
import numpy as np
sys.path.insert(0,str(ROOT/'inputs/kit'))
from train import fft_targets,read as kit_read
from prepare import canonical
from scipy.signal import find_peaks
BASE='025ceb9ba5ae3dd75df7f15bdc7f09eaa7f976f7'
KIT='34f043e00500eaf7151ae4c8aa8e0ad504c5e6a4'
SPLITS=('train','development')
PHASE=np.arange(512)/512-.5
def gz(path,data):
    atomic(path,gzip.compress(data,compresslevel=6,mtime=0))
def table(path,rows,cols):
    s=io.StringIO(newline='');w=csv.writer(s);w.writerow(cols);w.writerows(rows);gz(path,s.getvalue().encode())
def tablespec():
    cols=layout()
    old=next(c for c in cols if c['source']=='observation.passband');pos=cols.index(old)
    cols[pos:pos+1]=[dict(old,level=b,levels=BANDS,name='observation.passband__'+b) for b in BANDS]
    assert len(cols)==112 and len({c['name'] for c in cols})==112
    return dict(columns=cols,feature_names=[c['name'] for c in cols],provenance='Physical settings, named constraints and observation configuration. Fixed numerical and categorical values are retained. No curve-derived feature or ID. Inapplicable settings use the specified masks. No fitted scaling.',kit_commit=KIT)
def copy(src,dest):
    dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
def source_data(p):
    with np.load(p,allow_pickle=False) as z:
        m=json.loads(z['metadata'].item());mat=z['flux_native_W_m2'];med=z['normalization_native_W_m2']
        assert np.array_equal(PHASE,z['phase']) and np.array_equal(med,np.median(mat,axis=1))
        assert mat.dtype==np.dtype('<f8') and mat.shape==(len(BANDS),512) and np.all(np.isfinite(mat)&(mat>0))
        assert m['passbands']==BANDS and m['phase_sha256']==sha(PHASE.astype('<f8').tobytes())
    return m,mat,med
def benchmark(metrics,m,y):
    spec=np.fft.rfft(y)
    n=len(y)
    extrema=[]
    for sign in (1,-1):
        peaks,_=find_peaks(np.tile(sign*y,3),prominence=.01,width=(0,.02*n))
        extrema.extend((peaks[(peaks>=n)&(peaks<2*n)]-n).tolist())
    for k in (16,32,48,63):
        cut=spec.copy();cut[k+1:]=0
        err=np.fft.irfft(cut,n=n)-y
        for scope in ('all','band/'+m['band'],'region/'+m['region']):
            a=metrics.setdefault((scope,k),[0,0.,0.,0,0.]);a[0]+=1;a[1]+=float(err@err);a[2]=max(a[2],float(np.max(abs(err))))
            if extrema:a[3]+=len(extrema);a[4]=max(a[4],float(np.max(abs(err[extrema]))))
def archive_assets(out):
    for name in ('table-manifest.json','templates.json','pilot.json'):
        copy(ROOT/'inputs'/name,out/'provenance'/name)
    copy(ROOT/'inputs/plan/freeze.json',out/'sampling/freeze.json')
    for path in sorted((ROOT/'inputs/plan').glob('*.jsonl')):
        gz(out/'sampling'/(path.name+'.gz'),path.read_bytes())
    for wave in sorted((ROOT/'inputs').glob('reserve-*')):
        d=out/'sampling'/wave.name
        copy(wave/'freeze.json',d/'freeze.json')
        for path in wave.glob('*.jsonl'):gz(d/(path.name+'.gz'),path.read_bytes())
    for name in ('freeze_initial.py','freeze.py','panel.py','tables.py','setup_tables.py','native_inputs.py','worker.py','common.py'):
        copy(ROOT/'software'/name,out/'method'/name)
    for path in (ROOT/'software/pinned').glob('*'):
        if path.is_file():copy(path,out/'method/pinned'/path.name)
    denied=[]
    for p in sorted((ROOT/'results').glob('*/*.json')):
        denied.append(pack(read(p))+b'\n')
    gz(out/'sampling/native-refusals.jsonl.gz',b''.join(denied))
def fft_shard(path,items,split,spec,receipt,schema_sha,metrics,idx):
    rows=collections.defaultdict(list)
    for m,mat,med in items:
        for b,band in enumerate(BANDS):
            obs=dict(m['observation'],passband=band)
            row=dict(m,observation=obs,unknown=[])
            target=canonical(PHASE,mat[b])
            y=mat[b]/med[b]
            assert np.array_equal(target,np.roll(y,-256).astype('f4'))
            cid=m['curve_ids'][b];gid=m['group_id']
            assert cid==sha(('multiband-10k-20261211/'+gid+'/'+band).encode())
            st='/'.join([m['mode'],m['inputs']['primary']['atmosphere'],band])
            vals=dict(x=encode(row,spec['columns']),flux=target,curve_id=cid,group=gid,stratum=st,passband=band,eligible=True,
                      native_stored_samples=512,repeated_orbital_endpoint=False,native_flux_median_W_m2=med[b],normalization_median=1.,source_phase_min=-.5,
                      source_flux_normalization='native W/m²; divided by per-band full-grid median for this target',source_phase_grid='-0.5 + arange(512)/512')
            idx.append((cid,split,gid,band,512,path.name,len(rows['flux'])))
            for key,val in vals.items():rows[key].append(val)
            if split=='development':benchmark(metrics,dict(band=band,region=m['region']),target.astype('f8'))
    flux=np.asarray(rows['flux']);coef=fft_targets(flux,63)
    exact=np.fft.rfft(flux.astype('f8'))/512
    expected=np.c_[exact[:,0].real,2*exact[:,1:64].real,-2*exact[:,1:64].imag]
    assert np.max(np.abs(expected-coef))<3e-7
    src=dict(corpus='paulnord/phoebe-native-corpus',release='multiband-10k-20261211',commit=receipt['public_commit'],phase_zero='t0_supconj')
    conv=conventions(src,split,512,63);conv['flux_normalization']='native W/m² / whole-curve median for this passband'
    role='validation' if split=='development' else 'train'
    np.savez_compressed(path,**rows,coef=coef,phase=np.arange(512)/512,role=role,feature_names=spec['feature_names'],encoding_sha256=schema_sha,source_checksum_manifest_sha256=receipt['manifest_sha256'],**conv)
    checked=kit_read(path,role)
    assert len(checked['curve_id'])==len(flux)
def native_shard(path,items,split,idx):
    meta,mat,med=zip(*items)
    np.savez_compressed(path,phase=PHASE,passband=BANDS,protected_split=split,group_id=[m['group_id'] for m in meta],
                        curve_id=[m['curve_ids'] for m in meta],metadata=[pack(m).decode() for m in meta],
                        flux_native_W_m2=np.stack(mat),normalization_native_W_m2=np.stack(med))
    with np.load(path,allow_pickle=False) as z:
        assert np.array_equal(z['flux_native_W_m2'],np.stack(mat))
        for i,m in enumerate(meta):
            for b,band in enumerate(BANDS):
                idx.append((m['curve_ids'][b],split,m['group_id'],band,512,path.name,i,b))
def generate(kind,root,files,smoke=False):
    native=kind=='native'
    spec=tablespec()
    receipt=None if native else (dict(public_commit=BASE,manifest_sha256='smoke') if smoke else read(ROOT/'receipts/native.json'))
    if native:
        if not smoke:archive_assets(root)
    else:
        write(root/'features.json',spec)
        for name in ('package_data.py','features.py','target_layout.py'):
            copy(ROOT/'software'/name,root/'method'/name)
    groups=set();ids=set();cells={};coverage=collections.defaultdict(list);hosts=collections.Counter();moves=collections.defaultdict(list)
    counts=collections.Counter();metrics={};peak=collections.defaultdict(list)
    for split in SPLITS:
        paths=files[split];idx=[]
        for j in range(0,len(paths),40):
            part=paths[j:j+40];items=[source_data(p) for p in part]
            for m,mat,med in items:
                g=m['group_id'];c=m['neighborhood_id'];assert g not in groups and m['partition']==split and cells.setdefault(c,split)==split
                groups.add(g);assert not ids.intersection(m['curve_ids']);ids.update(m['curve_ids']);counts[split]+=1;hosts[m['host']]+=1
                coverage[(split,m['region'],m['mode'],m['inputs']['primary']['atmosphere'])].append(m['inputs']['primary']['teff_K'])
                if native:
                    relative=mat/med[:,None]
                    for band,v in zip(BANDS,np.max(abs(relative-relative[:1]),axis=1)):peak[(split,band)].append(float(v))
            p=root/('records' if native else 'cohorts')/split/(f'{split}-512-{j//40:04}.npz')
            p.parent.mkdir(parents=True,exist_ok=True)
            if native:native_shard(p,items,split,idx)
            else:fft_shard(p,items,split,spec,receipt,filehash(root/'features.json'),metrics,idx)
        index_columns=['curve_id','protected_split','protected_group','passband','native_phase_count','file','design_row','band_row'] if native else ['curve_id','protected_split','protected_group','passband','native_phase_count','file','row']
        table(root/'index'/(split+'.csv.gz'),sorted(idx),index_columns)
    assert len(groups)*10==len(ids)
    if not smoke:assert len(groups)==read(ROOT/'native-complete.json')['complete']==10000 and len(hosts)==4
    summary=dict(settings=len(groups),curves=len(ids),passbands=BANDS,splits_settings=counts,native_phase_count=512,host_settings=hosts,
                 coverage=[dict(split=k[0],region=k[1],geometry=k[2],primary_atmosphere=k[3],settings=len(v),curves=len(v)*10,min_T1_K=min(v),max_T1_K=max(v)) for k,v in sorted(coverage.items())])
    if native:
        summary.update(sampling_source_revision=BASE,max_abs_change_vs_V=[dict(split=k[0],band=k[1],median=float(np.median(v)),p95=float(np.quantile(v,.95)),max=max(v)) for k,v in sorted(peak.items())])
    else:
        summary.update(source=receipt,feature_schema_sha256=filehash(root/'features.json'),reconstruction=[dict(scope=s,harmonics=k,curves=a[0],rms=float(np.sqrt(a[1]/(512*a[0]))),worst_point=a[2],narrow_extrema=a[3],worst_point_at_narrow_extremum=a[4]) for (s,k),a in sorted(metrics.items())])
    write(root/'summary.json',summary)
    text=(ROOT/'software'/('native-readme.md' if native else 'fft-readme.md')).read_text().replace('SETTING_COUNT',f'{len(groups):,}').replace('CURVE_COUNT',f'{len(ids):,}')
    if not native:text=text.replace('NATIVE_REVISION',receipt['public_commit'])
    (root/'README.md').write_text(text)
    paths=sorted(p for p in root.rglob('*') if p.is_file())
    atomic(root/'SHA256SUMS',''.join(f'{filehash(p)}  {p.relative_to(root).as_posix()}\n' for p in paths).encode())
    checksum_files(root)
def main(kind):
    if read(ROOT/'native-complete.json')['complete']!=10000:
        from complete import finish
        finish()
    final=ROOT/'publication'/PREFIX[kind]
    if (final/'SHA256SUMS').is_file():checksum_files(final);return
    final.parent.mkdir(parents=True,exist_ok=True)
    files={sp:sorted((ROOT/'results').glob(sp+'_*/*.npz')) for sp in SPLITS}
    with tempfile.TemporaryDirectory(dir=final.parent) as stage:
        out=Path(stage)/'bundle';out.mkdir();generate(kind,out,files);os.rename(out,final)
if __name__=='__main__':main(sys.argv[1])
