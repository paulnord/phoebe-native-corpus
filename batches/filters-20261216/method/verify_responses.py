"""Extract the actual PHOEBE response, record its source and ensure it matches the Dev tables."""
from pathlib import Path
import json,os,hashlib
from astropy.io import fits
import numpy as np
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
inputs=Path("inputs")
manifest=json.loads((inputs/"table-manifest.json").read_text())
prior=json.loads((Path(os.environ['LAB'])/'site/examples/filter-comparison.json').read_text())['curves']
out={}
for b,item in manifest.items():
    path=Path("tables")/item["file"]
    assert digest(path)==prior[b]["table_sha256"]==item['sha256']
    with fits.open(path,checksum=True) as h:
        header=h[0].header
        assert b==header['PBSET']+':'+header['PBNAME']
        data=h["PTFTABLE"].data
        w,r=data['wl'].astype(float),data['fl'].astype(float)
        assert (np.isfinite(w)&np.isfinite(r)).all() and np.all(np.diff(w)>0.) and r.min()>=0 and r.max()>0
        csv=inputs/(path.stem+".csv")
        a=np.c_[w,r]
        np.savetxt(csv,a,header="wavelength_m,response",comments="",delimiter=",",fmt="%.17g")
        np.testing.assert_array_equal(a,np.loadtxt(csv,skiprows=1,delimiter=','))
        out[b]=dict(**item,attribution=header['REFERENC'],interpolation_order=header.get('PTFORDER'),response_file=csv.name,response_sha256=digest(csv),samples=len(w),wavelength_nm=[w[0]*1e9,w[-1]*1e9],weighting="energy",convention="PHOEBE 2.5.4 tabulated passband, energy-weighted intensity as in the original paired corpus. No added wavelength factor.")
        print(b,len(w),out[b]['wavelength_nm'],digest(csv)[:14])
(inputs/'responses.json').write_text(json.dumps(out,indent=2)+'\n')
