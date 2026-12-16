"""Create a local 2MASS passband with IPAC's photon factor already included in the tabulated RSR."""
import os,sys,re,hashlib,json,io
from pathlib import Path
os.environ.update(PHOEBE_ENABLE_PLOTTING='FALSE',PHOEBE_ENABLE_ONLINE_PASSBANDS='FALSE',PHOEBE_ENABLE_MPI='FALSE',PHOEBE_MULTIPROC_NPROCS='0',PHOEBE_ENABLE_PROGRESSBARS='FALSE')
import numpy as np,phoebe as ph
from astropy.io import fits
from phoebe.atmospheres import models,passbands as pbs
root=Path(__file__).resolve().parent
inp=root/'inputs'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read_source(tag):
    n={'J':1,'H':2,'Ks':3}[tag]
    path=inp/f'ipac-{n}.html'
    text=path.read_text()
    assert '2MASS' in text and 'Relative Spectral Response' in text
    a=np.loadtxt(io.StringIO(text.split('<pre>')[1].split('</pre>')[0]))
    assert len(a)==[107,58,76][n-1]
    assert np.all(np.diff(a[:,0])>0) and a[:,1].max()==1. and a[:,1].min()==a[0,1]==a[-1,1]==0
    return n,path,a
def independently_check(pb,atm,a):
    # Direct integration of F_lambda times IPAC RSR. No second wavelength factor.
    mask=(atm.wls>=pb.ptf_table['wl'][0])&(atm.wls<=pb.ptf_table['wl'][-1])
    x=atm.wls[mask]
    assert len(x)>100
    weights=(np.r_[0,np.diff(x)]+np.r_[np.diff(x),0])/2
    weight=weights*np.interp(x,a[:,0]*1e-6,a[:,1])
    area=np.trapezoid(a[:,1],a[:,0]*1e-6)
    np.testing.assert_allclose(area,pb.ptf_area,rtol=1e-11,atol=0)
    nd=pb.ndp[atm.name]
    errors=[];doubled=[]
    for fn in sorted(atm.models):
        index=tuple(np.flatnonzero(axis==value)[0] for value,axis in zip(atm.parse_rules(Path(fn).name),nd.axes))
        with fits.open(fn) as hd:
            raw=hd[0].data[:,mask]*atm.units
        z=np.log10(atm.limb_treatment(raw@weight)/area)
        saved=nd.table['imu@energy']['grid'][index].ravel()
        errors.append(np.max(np.abs(z-saved)))
        doubled.append(abs(z[-1]-np.log10((raw@(weight*x))[-1]/np.dot(weight,x))))
    assert max(errors)<1.e-9 and np.isfinite(errors).all()
    assert max(doubled)>1.e-5
    return dict(log10_imu_max_error=float(max(errors)),n_mu=len(atm.mus),spectra=atm.nmodels,wavelengths=len(x),
                extra_lambda_log10_inorm_median_error=float(np.median(doubled)))
def build(tag):
    assert ph.__version__=='2.5.4'
    if tag!='J': assert json.loads((inp/'j-qualification.json').read_text())['passed']
    n,path,a=read_source(tag)
    curve=inp/f'2mass_{tag.lower()}.txt'
    np.savetxt(curve,a,fmt='%.17g',header='wavelength_um IPAC_photon_counting_response')
    target=root/'tables'/f'2mass_{tag.lower()}.fits'
    receipt=inp/f'2mass_{tag.lower()}.json'
    if receipt.exists():
        assert sha(target)==json.loads(receipt.read_text())['sha256']
        print('Verified cached table',tag)
        return
    band=f'2MASS:{tag}'
    pb=pbs.Passband(ptf=str(curve),pbset='2MASS',pbname=tag,wlunits=ph.u.um,
        calibrated=False,reference='Cohen et al. 2003 AJ 126 1090, IPAC All-Sky VI.4.a',
        comment='Photon factor in IPAC RSR. Use PHOEBE energy weighting.',ptf_order=1)
    pb.compute_intensities(models.BlackbodyModelAtmosphere(),include_mus=False,include_ld=False,verbose=False)
    checks={}
    for kind,cls in [('tmap_sdO',models.TMAPsdOModelAtmosphere),('ck2004',models.CK2004ModelAtmosphere)]:
        folder=root/'spectra'/kind
        meta=json.loads((root/'archives'/kind/'verified.json').read_text())
        assert json.loads((folder/'extracted.json').read_text())['sha256']==meta['sha256']
        atm=cls.from_path(str(folder),wls_file='wavelengths.npy' if kind=='tmap_sdO' else None)
        assert atm.wls.min()<a[0,0]*1e-6<a[-1,0]*1e-6<atm.wls.max()
        assert len(atm.models)==(3800 if kind=='ck2004' else 870)
        assert len(set(map(tuple,atm.indices)))==atm.nmodels
        print(band,'computing',kind,atm.nmodels,flush=True)
        pb.compute_intensities(atm,include_mus=True,include_ld=True,include_extinction=False,verbose=False)
        pb.save(str(target))
        saved=pbs.Passband.load(str(target))
        check=independently_check(saved,atm,a)
        check['source']=meta
        check['axes']={k:v.tolist() for k,v in atm.basic_axes.items()}
        checks[kind]=check
        print(kind,check['log10_imu_max_error'],flush=True)
    assert (saved.pbset,saved.pbname)==('2MASS',tag)
    np.testing.assert_allclose(saved.ptf_table['wl'],a[:,0]*1e-6,atol=0,rtol=2e-15)
    np.testing.assert_array_equal(saved.ptf_table['fl'],a[:,1])
    required={'blackbody:Inorm'}|{a+':'+kind for a in ('ck2004','tmap_sdO') for kind in ('Imu','Inorm','ld','ldint')}
    assert required<=set(saved.content)
    meta=dict(file=target.name,band=band,content=list(saved.content),sha256=sha(target),bytes=target.stat().st_size,
        weighting='energy',convention='IPAC RSR incorporates wavelength for photon counting. Integrate directly against F_lambda.',
        url=f'https://www.ipac.caltech.edu/2mass/releases/allsky/doc/sec6_4a.tbl{n}.html',response_source_sha256=sha(path),
        response_file=curve.name,response_sha256=sha(curve),samples=len(a),wavelength_um=[a[0,0],a[-1,0]],
        interpolation_order=1,phoebe=ph.__version__,attribution='Cohen et al. 2003 AJ 126 1090, IPAC All-Sky VI.4.a',
        wavelength_nm=float(saved.effwl.to_value(ph.u.nm)),validation=checks)
    receipt.write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('Verified',band,meta['sha256'])
if __name__=='__main__':build(sys.argv[1])
