"""Compute a complete set of native passband curves on a single, unchanged binary."""
import base64, contextlib, io, sys
from common import ROOT, DRIVERS, HASHES, filehash, read, pack, set_env, sha
from tables import BANDS
from worker import member, reason
import os
regime=sys.argv[1]
set_env(regime)
os.environ['PHOEBE_PBDIR']=str(ROOT/('pb-'+regime))
with contextlib.redirect_stdout(sys.stderr):
    import numpy as np, phoebe, libphoebe
    sys.path.insert(0,str(ROOT/'software/pinned'))
    if regime=='ordinary':
        import ordinary as engine, native_planck
        assert filehash(native_planck.__file__)=='0012f9b7a186c74533e0b83af039a71a566b8b2de864692601a79ee276def26d'
        native_planck.install_low_temperature_planck()
    else:
        import hot as engine
    phoebe.interactive_checks_off()
    phoebe.interactive_constraints_on()
    phoebe.multiprocessing_off()
    assert phoebe.__version__=='2.5.4' and filehash(engine.__file__)==DRIVERS[regime]
    extsha=filehash(libphoebe.__file__)
    expected=dict(HASHES[regime],**{b:t['sha256'] for b,t in read(ROOT/'inputs/table-manifest.json').items()})
    installed=phoebe.list_installed_passbands(full_dict=True)
    for b,checksum in expected.items():
        assert filehash(installed[b]['fname'])==checksum,(b,installed[b]['fname'])
    templates=read(ROOT/'inputs/templates.json')
from unittest.mock import patch
from phoebe.frontend.bundle import Bundle
original=Bundle.run_compute
BANDS=BANDS[1:]
def first_band(bundle,*a,**kw):
    bundle.set_value('passband',value=BANDS[0],context='dataset',dataset='observed_lc')
    return original(bundle,*a,**kw)

def compute(group):
    variant=group['members'][0]
    p=variant['parameters']
    band=BANDS[0]
    mode=group['mode']
    try:
        # The grazing panel uses the same native eclipse calculation as each other region.
        # No separate horizon-only diagnostic is needed for a single sampled inclination.
        with patch.object(Bundle,'run_compute',first_band):
            row=member(dict(group,region='passband-panel'),variant,'production',engine,np,templates)
        raw=[np.asarray(row['flux_native_W_m2'],dtype='<f8')]
        b=(engine._hot_bundles[p['hot_atmosphere']] if regime=='hot' else
           engine._contact_bundle if mode=='contact' else engine._semi_bundles[p['donor']] if mode.startswith('semi') else engine._bundle)
        kw=dict(dataset='observed_lc',context='dataset')
        assert b.get_value('passband',**kw)==BANDS[0]
        times=b.get_value('times',model='ui_model',dataset='observed_lc').copy()
        assert np.array_equal(b.get_value('compute_phases',**kw),np.asarray(row['phase']))
        for band in BANDS[1:]:
            b.set_value('passband',value=band,**kw)
            b.set_value('intens_weighting',value='photon' if band=='INTWFC:i' else 'energy',**kw)
            assert b.get_value('passband',**kw)==band
            b.run_compute(model='ui_model',overwrite=True,progressbar=False)
            flux=np.asarray(b.get_value('fluxes',dataset='observed_lc',model='ui_model'),dtype='<f8')
            assert np.array_equal(times,b.get_value('times',model='ui_model',dataset='observed_lc'))
            if flux.shape!=(512,) or not np.all(np.isfinite(flux)&(flux>0)):raise ValueError('Invalid native flux')
            raw.append(flux.copy())
        b.set_value('passband',value=BANDS[0],**kw)
        b.set_value('intens_weighting',value='energy',**kw)
    except (ValueError,RuntimeError,TypeError) as err:
        if isinstance(err,TypeError) and not any(x in str(err).lower() for x in ('projection','triangles','marching','mesh','convergence','roche','surface element')):
            raise
        if any(x in str(err) for x in ('adapter:', 'Roche fraction mismatch','Unexpected surface feature','not installed','not available locally','online passband','not in the list of available choices')): raise
        return dict(ok=False,group_id=group['group_id'],failed_band=band,reason=reason(err),detail=str(err)[:1500],cause=str(err.__cause__ or '')[:700])
    obs=row['observation'].copy()
    del obs['passband']
    obs['intensity_weighting_by_band']={b:('photon' if b=='INTWFC:i' else 'energy') for b in BANDS}
    if 'INTWFC:i' in BANDS:obs['intensity_weighting']='per-band'
    meta={k:row[k] for k in ('inputs','derived','driver_parameters','native_settings','physics_commit','physics_sha256','phoebe_version','host','numerical_profile')}
    meta.update(group_id=group['group_id'],physical_design_id=group['group_id'],partition=group['partition'],region=group['region'],neighborhood_id=group.get('neighborhood_id'),variant=variant.get('variant'),mode=mode,regime=regime,sampling_details=group.get('sampling_details'),proposed_projected_separation_ratio=variant.get('proposed_projected_separation_ratio'),passbands=BANDS,observation=obs,table_sha256=expected,native_extension_sha256=extsha,phase_sha256=row['phase_sha256'])
    mat=np.stack(raw);med=np.median(mat,axis=1)
    curve_ids=[sha(('2mass-wfc-20261216/'+group['group_id']+'/'+name).encode()) for name in BANDS]
    meta['curve_ids']=curve_ids
    buf=io.BytesIO()
    np.savez_compressed(buf,flux_native_W_m2=mat,normalization_native_W_m2=med,phase=np.asarray(row['phase']),metadata=pack(meta).decode())
    return dict(ok=True,group_id=group['group_id'],payload=base64.b64encode(buf.getvalue()).decode())
for line in sys.stdin:
    import json
    with contextlib.redirect_stdout(sys.stderr):
        group=json.loads(line)
        try: result=compute(group)
        finally:
            # Fresh bundle for the next setting, even after a refused band.
            engine._hot_bundles.clear() if regime=='hot' else engine._reset_curve_bundle(group['members'][0]['parameters'])
    print('PANEL '+pack(result).decode(),flush=True)
