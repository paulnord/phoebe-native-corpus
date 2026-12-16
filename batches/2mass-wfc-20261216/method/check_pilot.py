from pilot import *
import shutil
checks=[]
bands=list(json.load(open("inputs/table-manifest.json")))
samples=json.load(open("inputs/pilot.json"))
manifest=json.load(open("inputs/table-manifest.json"))
Path("checkpoint").mkdir(exist_ok=True)
for j,(k,g) in enumerate(samples.items()):
    key=g['group_id']
    base=None
    for h in hosts:
        files=[Path('pilot')/(h+'-'+key+'.'+kind+'.npz') for kind in ('panel','joint')]
        with np.load(files[0]) as single,np.load(files[1]) as multi:
            a,b=single['flux_native_W_m2'],multi['flux_native_W_m2']
            m=json.loads(multi['metadata'].item())
            assert m['passbands']==bands and json.loads(single['metadata'].item())['passbands']==bands
            assert m['driver_parameters']==g['members'][0]['parameters'] and m['host']==h
            assert all(manifest[x]['sha256']==m['table_sha256'][x] for x in bands)
            assert np.array_equal(np.arange(512)/512-.5,single['phase']) and np.array_equal(single['phase'],multi['phase'])
            assert a.shape==b.shape==(len(bands),512) and np.isfinite(b).all() and (b>0).all()
            if base is None:base=b
            assert m['observation']['intensity_weighting_by_band']=={name:('photon' if name=='INTWFC:i' else 'energy') for name in bands} and m['observation']['phase_zero']=='t0_supconj'
            diffs=np.max(abs(b/a-1),axis=-1); hosts_diff=np.max(abs(b/base-1),axis=-1)
            assert max(diffs.max(),hosts_diff.max())<1e-8,(h,k,diffs,hosts_diff)
            checks.append(dict(group=key,stratum=k,host=h,atmospheres=[m['inputs'][i]['atmosphere'] for i in ['primary','secondary']],
               max_relative_error_vs_cabbage=dict(zip(bands,hosts_diff.tolist())),max_relative_error_joint_vs_separate=dict(zip(bands,diffs.tolist())),
               sha256_native_extension=m['native_extension_sha256'],sha256_table=m['table_sha256'],
               sha256_flux_by_band={name:hashlib.sha256(arr.astype('<f8').tobytes()).hexdigest() for name,arr in zip(bands,b)}))
print('checks',len(checks),'max relative difference',max(max(x['max_relative_error_vs_cabbage'].values()) for x in checks),'max joint difference',max(max(x['max_relative_error_joint_vs_separate'].values()) for x in checks))
assert len(checks)==len(hosts)*len(samples)
for j,g in enumerate(samples.values()):
    key=g['group_id']
    target=Path('checkpoint')/(key+'.npz')
    if not target.is_file():shutil.copyfile(Path('pilot')/(hosts[j%len(hosts)]+'-'+key+'.joint.npz'),target)
Path('inputs/pilot-check.json').write_text(json.dumps(dict(passed=True,settings_per_host=len(samples),passbands=bands,phases=512,checks=checks,unsupported=[],native_failures=[]),indent=2)+'\n')
