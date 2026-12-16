"""Validate J first. Retain its exact flux and attach only the missing bands after qualification."""
from pilot import *
from collections import defaultdict
import shutil
def put(file,data):
    Path(file).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def read(file):return json.loads(Path(file).read_bytes())
def sha(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()
names={'j':['J'],'hk':['H','Ks','WFC'],'full':['J','H','Ks','WFC']}
def design():
    _,gs=source()
    group=defaultdict(list)
    for g in gs.values():
        if g['partition']=='train':group[strata(g)].append(g)
    selected={};pilot={};stress={}
    def p(g):return g['members'][0]['parameters']
    for k,items in group.items():
        selected[k]=items[0];pilot[k]=items[1]
        extreme={'cool-companion':lambda g:p(g)['primary_teff']*p(g)['temperature_ratio'],
            'cool-primary':lambda g:p(g)['primary_teff'],'hot-primary':lambda g:-p(g)['primary_teff'],
            'high-eccentricity':lambda g:-p(g)['eccentricity'],
            'hot-companion':lambda g:-p(g)['primary_teff']*p(g)['temperature_ratio']}
        if 'ordinary' not in k:
            extreme.update({'heated':lambda g:-p(g)['irradiation']*p(g)['hot_efficiency'],
                            'min-logHe':lambda g:p(g)['hot_loghefrac'],'max-logHe':lambda g:-p(g)['hot_loghefrac']})
        seen={items[0]['group_id'],items[1]['group_id']}
        for label,f in extreme.items():
            if len({f(g) for g in items})<2:continue
            candidate=min(items,key=f)
            if candidate['group_id'] not in seen:
                stress[k+'/'+label]=candidate
                seen.add(candidate['group_id'])
    assert len(selected)==len(pilot)==9
    put('inputs/pilot.json',pilot)
    put('inputs/j-pilot.json',selected)
    put('inputs/j-stress.json',stress)
    print(len(selected),len(stress),len(pilot))
def configure(stage):
    if stage!='j':assert read('inputs/j-qualification.json')['passed']
    manifest={}
    for tag in names[stage]:
        record=read('inputs/intwfc_i.json' if tag=='WFC' else f'inputs/2mass_{tag.lower()}.json')
        assert (record['band'],record['weighting'])==(('INTWFC:i','photon') if tag=='WFC' else ('2MASS:'+tag,'energy'))
        assert sha('tables/'+record['file'])==record['sha256']
        assert sha('inputs/'+record['response_file'])==record['response_sha256']
        assert all(record['validation'][atm]['log10_imu_max_error']<1.e-6 for atm in ('ck2004','tmap_sdO'))
        manifest[record['band']]=record
    put('inputs/table-manifest.json',manifest)
    put('inputs/responses.json',manifest)
    Path('software/tables.py').write_text('BANDS='+repr(['Johnson:V']+list(manifest))+'\n')
def run(stage):
    bands=['INTWFC:i' if tag=='WFC' else '2MASS:'+tag for tag in names[stage]]
    assert list(read('inputs/table-manifest.json'))==bands
    manifest=read('inputs/responses.json')
    out=Path('pilot')/stage
    out.mkdir(exist_ok=True)
    samples=read('inputs/j-pilot.json')
    stress=read('inputs/j-stress.json')
    jobs=[(h,k,g) for k,g in samples.items() for h in hosts]+[(hosts[i%4],k,g) for i,(k,g) in enumerate(stress.items())]
    def one(job):
        h,k,g=job
        dest=out/(h+'-'+g['group_id'])
        target=dest.with_suffix('.npz')
        if not target.is_file():
            with dest.with_suffix('.log').open('w') as log:
                proc=subprocess.run(command(h,g['regime'],'joint'),input=json.dumps(g)+'\n',text=True,stdout=subprocess.PIPE,stderr=log,check=True,timeout=1200)
            r,=[json.loads(x[6:]) for x in proc.stdout.splitlines() if x.startswith('PANEL ')]
            if not r['ok']:
                put(dest.with_suffix('.json'),r)
                return dict(group=g['group_id'],stratum=k,host=h,reason=r,ok=False)
            tmp=dest.with_suffix('.tmp')
            tmp.write_bytes(base64.b64decode(r.pop('payload'),validate=True));tmp.replace(target)
        with np.load(target) as z:
            m=json.loads(str(z['metadata']))
            f=z['flux_native_W_m2']
            assert f.shape==(len(bands),512) and np.isfinite(f).all() and f.min()>0
            assert np.array_equal(z['phase'],np.arange(512)/512-.5) and m['observation']['phase_zero']=='t0_supconj'
            assert m['observation']['intensity_weighting_by_band']=={name:('photon' if name=='INTWFC:i' else 'energy') for name in bands} and m['host']==h
            assert np.array_equal(np.median(f,axis=1),z['normalization_native_W_m2'])
            assert m['passbands']==bands and m['driver_parameters']==g['members'][0]['parameters']
            assert all(m['table_sha256'][b]==manifest[b]['sha256'] for b in bands)
            return dict(group=g['group_id'],stratum=k,host=h,atmospheres=[m['inputs'][c]['atmosphere'] for c in ['primary','secondary']],
                sha256_table=m['table_sha256'],sha256_flux_by_band={b:hashlib.sha256(a.astype('<f8').tobytes()).hexdigest() for b,a in zip(bands,f)},ok=True)
    with cf.ThreadPoolExecutor(16) as pool:checks=list(pool.map(one,jobs))
    for k,g in samples.items():
        rows=[r for r in checks if r['stratum']==k]
        if not all(r['ok'] for r in rows):continue
        base=None
        for r in rows:
            with np.load(out/(r['host']+'-'+g['group_id']+'.npz')) as z:
                f=z['flux_native_W_m2']
                if base is None:base=f
                errs=np.abs(f/base-1).max(axis=1)
                r['max_relative_error_vs_cabbage']=dict(zip(bands,errs.tolist()))
                r['ok']=bool(errs.max()<1.e-8)
    passed=all(r['ok'] for r in checks)
    put('inputs/'+stage+'-qualification.json',dict(passed=passed,bands=bands,checks=checks,common=len(samples),stress=len(stress)))
    assert passed,[r for r in checks if not r['ok']]
    print(stage,len(checks),'accepted')
def combine():
    for stage in ['j','hk']:assert read('inputs/'+stage+'-qualification.json')['passed']
    groups=list(read('inputs/j-pilot.json').values())+list(read('inputs/j-stress.json').values())
    for i,g in enumerate(groups):
        h=hosts[(i if i<9 else i-9)%4]
        name=h+'-'+g['group_id']+'.npz'
        target=Path('checkpoint')/(g['group_id']+'.npz')
        if target.exists():continue
        with np.load(Path('pilot/j')/name) as a,np.load(Path('pilot/hk')/name) as b:
            m,n=[json.loads(str(z['metadata'])) for z in (a,b)]
            for k in set(m)-{'curve_ids','table_sha256','passbands','native_settings','observation'}:assert m[k]==n[k],(k,name)
            for k,v in m['observation'].items():
                if not k.startswith('intensity_weighting'):assert v==n['observation'][k],(k,name)
            assert all(v==n['native_settings'][k] for k,v in m['native_settings'].items())
            m['native_settings']=n['native_settings']
            m['observation']['intensity_weighting']='per-band'
            m['observation']['intensity_weighting_by_band'].update(n['observation']['intensity_weighting_by_band'])
            m['passbands']+=n['passbands'];m['curve_ids']+=n['curve_ids']
            m['table_sha256'].update(n['table_sha256'])
            m['dataset_by_band']=dict(zip(m['passbands'],['observed_lc','observed_lc','filter01_lc','filter02_lc']))
            m['native_calls']=[['2MASS:J'],['2MASS:H','2MASS:Ks','INTWFC:i']]
            f=np.vstack([a['flux_native_W_m2'],b['flux_native_W_m2']])
            tmp=target.with_suffix('.tmp')
            with tmp.open('wb') as fp:
                np.savez_compressed(fp,phase=a['phase'],flux_native_W_m2=f,normalization_native_W_m2=np.median(f,axis=1),metadata=json.dumps(m))
            tmp.replace(target)
    print('Kept',len(groups),'qualified panels')
if __name__=='__main__':
    {'configure':configure,'design':design,'run':run,'combine':combine}[sys.argv[1]](*sys.argv[2:])
