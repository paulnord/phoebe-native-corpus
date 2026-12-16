"""Write per-band, lazy-loaded Ou 5 samples. Preserve raw flux in the separate corpus."""
import os
from pathlib import Path
from dispatch import check,read,put,sha,tables,np
lab=Path(os.environ['LAB'])
out=lab/'site/experiment/ou5'
out.mkdir(exist_ok=True)
archive=lab/'site/engine/ou5'
refs=read(archive/'manifest.json')
pilot=read('inputs/pilot.json')
rt=read('inputs/runtime-check.json')
assert all(max(v.values())<1e-8 for v in pilot['max_relative_error'].values())
assert all(rt['checks'][b]['passed'] for b in tables)
design=read('inputs/grid.json')
receipt=read('native_grid-receipts.json')
assert len(receipt)==len(design)
raw={b:[] for b in tables}
index=dict(phases=512,phase_zero='t0_supconj',mesh_target=600,presets={},bands={})
for pos,r in enumerate(design):
    f=Path('checkpoint')/(r['id']+'.npz')
    assert sha(f)==receipt[r['id']]
    native=check(f,r)
    d=dict(zip(r['bands'],native,strict=True))
    source=r['source']
    fixed=r['parameters'].copy()
    angle=fixed.pop('inclination')
    preset=index['presets'].setdefault(source,dict(fixed=fixed,offset=pos,angles=[]))
    assert fixed==preset['fixed'] and pos==preset['offset']+len(preset['angles'])
    preset['angles'].append(angle)
    if source not in d:
        ref=refs[source]
        assert angle==ref['params']['inclination']
        path=archive/(source[-1]+'.npz')
        assert sha(path)==ref['reference_sha256']
        with np.load(path) as z:
            d[source]=np.interp(np.arange(512)/512-.5,z['phase'],z['flux'])
        preset['archived_angle']=angle
        preset['archive_sha256']=ref['reference_sha256']
    for b in tables:raw[b].append(d[b]/np.median(d[b]))
for b,curves in raw.items():
    a=np.asarray(curves,dtype='<f8')
    assert a.shape==(123,512) and np.isfinite(a).all() and a.min()>0
    filename=b.lower().replace(':','_')+'.bin'
    path=out/filename
    path.write_bytes(a.astype('<f4').tobytes())
    error=float(np.abs(np.fromfile(path,dtype='<f4').reshape(a.shape)/a-1.).max())
    assert error<6.e-8
    index['bands'][b]=dict(name=filename,sha256=sha(path),count=len(a),max_relative_storage_error=error,
                          table_sha256=tables[b]['sha256'],weighting=tables[b]['weighting'])
put(out/'manifest.json',index)
print('Bytes per filter',path.stat().st_size,'total',sum(f.stat().st_size for f in out.iterdir()))
