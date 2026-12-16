"""Share one physical 600-triangle mesh across an observation-free hot binary panel."""
import sys,json,time,io,base64,hashlib,contextlib,os
from pathlib import Path
from unittest.mock import patch
root=Path(__file__).resolve().parents[1]
os.environ.update(PHOEBE_ENABLE_PLOTTING='FALSE',PHOEBE_ENABLE_ONLINE_PASSBANDS='FALSE',PHOEBE_ENABLE_MPI='FALSE',PHOEBE_MULTIPROC_NPROCS='0',PHOEBE_PBDIR=str(root/'pb'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
# Follow the established numerical profile used for this host in the parent corpus.
if os.uname().nodename.split('.')[0]=='somerville':
    os.environ['OPENBLAS_CORETYPE']='Haswell'
    os.environ['NPY_DISABLE_CPU_FEATURES']='X86_V4,AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL'
with contextlib.redirect_stdout(sys.stderr):
    import numpy as np,phoebe,model as engine
    from phoebe.frontend.bundle import Bundle
    phoebe.interactive_checks_off()
    phoebe.interactive_constraints_on()
    phoebe.multiprocessing_off()
    assert phoebe.__version__=='2.5.4'
    tables=json.loads((root/'inputs/tables.json').read_text())
    installed=phoebe.list_installed_passbands(full_dict=True)
    for b,t in tables.items():
        f=Path(installed[b]['fname'])
        assert hashlib.sha256(f.read_bytes()).hexdigest()==t['sha256'],(b,f)
original=Bundle.run_compute
grid=np.arange(512)/512-.5
def run(row):
    pars=engine.parameters(row['parameters'])
    assert pars['hot_atmosphere']=='tmap_sdO'
    bands=row.get('bands',list(tables))
    labels=['observed_lc']+['b%02d_lc'%i for i in range(1,len(bands))]
    def joint(bundle,*a,**kw):
        for i,(band,label) in enumerate(zip(bands,labels)):
            if i:bundle.add_dataset('lc',compute_phases=grid.copy(),dataset=label,passband=band)
            else:bundle.set_value('passband',dataset=label,value=band)
            bundle.set_value('pblum_mode',dataset=label,value='absolute')
            bundle.set_value('intens_weighting',dataset=label,value=tables[band]['weighting'])
            for star in ('primary','secondary'):
                assert bundle.get_value('ld_mode',dataset=label,component=star)=='interp'
        return original(bundle,*a,**kw)
    with patch.object(Bundle,'run_compute',joint):
        engine._ou5().native_flux(engine._hot_primary_flux,dict(pars,_ou5=True),'standard',grid,600)
    bundle=next(iter(engine._hot_bundles.values()))
    native=[]
    for b,label in zip(bands,labels):
        assert bundle.get_value('passband',dataset=label)==b
        assert bundle.get_value('intens_weighting',dataset=label)==tables[b]['weighting']
        assert bundle.get_value('pblum_mode',dataset=label)=='absolute'
        assert np.array_equal(bundle.get_value('compute_phases',dataset=label),grid)
        flux=bundle.get_value('fluxes',model='ui_model',dataset=label)
        assert np.isfinite(flux).all() and min(flux)>0,(b,'invalid')
        native.append(flux)
    f=np.array(native,dtype='<f8')
    assert f.shape==(len(bands),512)
    buf=io.BytesIO()
    np.savez_compressed(buf,flux_native_W_m2=f,phase=grid,metadata=json.dumps(dict(group_id=row['id'],partition=row['partition'],parameters=pars,bands=bands,host=os.uname().nodename.split('.')[0].lower(),phase_zero="t0_supconj",mesh=600,phoebe=phoebe.__version__)))
    return dict(ok=True,payload=base64.b64encode(buf.getvalue()).decode())
for line in sys.stdin:
    row=json.loads(line)
    try:
        with contextlib.redirect_stdout(sys.stderr):result=run(row)
    except Exception as e:
        import traceback
        traceback.print_exc()
        result=dict(ok=False,reason=str(e))
    finally:engine._hot_bundles.clear()
    print("PANEL "+json.dumps(result),flush=True)
