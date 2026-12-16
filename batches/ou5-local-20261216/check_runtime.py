"""Compare the shared-mesh sample with single-band calculations in the deployment engine."""
import os,json,sys,hashlib
from pathlib import Path
import numpy as np
lab=Path(os.environ['LAB'])
sys.path.insert(0,str(lab/'site/engine'))
os.environ.update(PHOEBE_ENABLE_PLOTTING='FALSE',PHOEBE_ENABLE_ONLINE_PASSBANDS='FALSE',PHOEBE_ENABLE_MPI='FALSE',PHOEBE_MULTIPROC_NPROCS='0')
import model,phoebe
from dispatch import common,check,tables,put,sha
phoebe.interactive_checks_off();phoebe.interactive_constraints_on();phoebe.multiprocessing_off()
expected=check('pilot/cabbage.npz',common)
indices=np.unique(np.r_[np.arange(0,512,32),[1,15,16,17,25,32,233,239,241,254,257,273,281,495,511]])
results=dict(engine_sha256=sha(model.__file__),indices=indices.tolist(),checks={})
for j,(b,manifest) in enumerate(tables.items()):
    p=dict(model.parameters(common['parameters']),_ou5=True,_matched_passband=b,model_passband=b)
    _,f=model._ou5().native_flux(model._hot_primary_flux,p,'preview',indices/512-.5,600)
    bundle=model._hot_bundles[('tmap_sdO',b,None,True)]
    assert bundle.get_value('intens_weighting@observed_lc')==manifest['weighting']
    assert sha(phoebe.list_installed_passbands(full_dict=True)[b]['fname'])==manifest['sha256']
    err=float(np.max(abs(f/expected[j,indices]-1)))
    print(b,err,flush=True)
    results['checks'][b]=dict(max_relative_error=err,passed=err<1e-8)
    model._hot_bundles.clear()
put('inputs/runtime-check.json',results)
assert all(item['passed'] for item in results['checks'].values())
