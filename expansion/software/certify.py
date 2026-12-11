"""Gate dispatch on reference agreement, then probe native CK2004 table support."""
from common import *
set_env('ordinary')
import numpy as np

def parity():
    spec=read(ROOT/'plan/freeze.json');reference=read(ROOT/'plan/reference.json')
    passed=[];report={};gold=None
    for host in ['cabbage','ada','boole','somerville']:
        try:
            folder=ROOT/'parity'/host;env={k:read(folder/(k+'.json')) for k in HASHES}
            for k,v in env.items():
                assert v['phoebe']=='2.5.4' and {b:t['sha256'] for b,t in v['tables'].items()}==HASHES[k] and v['driver_sha256']==DRIVERS[k]
            r=read(folder/'reference.json');assert r['complete'] and sha(pack(r['results']))==r['results_sha256']
            row=r['results'][0]['row'];x=np.array(row['phase']);y=np.array(row['flux']);raw=np.array(row['flux_native_W_m2'])
            assert np.array_equal(x,np.arange(512)/512-.5) and row['observation']['phase_zero']=='t0_supconj'
            shared=np.array(reference['archived_flux'])[:-1]
            assert np.array_equal(reference['archived_phase'][:-1],x[::4])
            scaled=y[::4]/np.median(y[::4]);archived=shared/np.median(shared)
            historical_max=float(np.max(abs(scaled-archived)))
            if gold is None:gold=(y,raw,row['inputs'],row['native_settings'])
            assert row['inputs']==gold[2] and row['native_settings']==gold[3]
            residual=y-gold[0];maxerr=float(max(abs(residual)));rms=float(np.sqrt(np.mean(residual**2)))
            native_relative=float(np.max(abs((raw-gold[1])/np.median(gold[1]))))
            tol=spec['parity_tolerances']
            assert maxerr<=tol['max_absolute'] and rms<=tol['rms'] and native_relative<=tol['max_absolute'] and historical_max<=tol['archived_shape_max']
            report[host]=dict(passed=True,max_absolute=maxerr,rms=rms,relative_raw_flux_difference=native_relative,original_common_sample_shape_max=historical_max,
                              flux_sha256=row['flux_sha256'],raw_flux_sha256=row['native_flux_sha256'],phase_sha256=row['phase_sha256'],
                              seconds=r['results'][0]['seconds'],peak_rss_MiB=r['results'][0]['max_rss_MiB'])
            passed.append(host)
        except Exception as err:report[host]=dict(passed=False,error=repr(err))
    write(ROOT/'parity/summary.json',{'baseline':passed[0] if passed else None,'passed':passed,'hosts':report,'tolerances':spec['parity_tolerances']})
    return passed
def support():
    import phoebe
    from phoebe.atmospheres.passbands import InterpQuery
    from astropy import constants as c
    G=phoebe.c.G.to('solRad3/(solMass d2)').value
    gsolar=(c.GM_sun/c.R_sun**2).to('cm/s2').value
    paths=phoebe.list_installed_passbands(full_dict=True)
    for band in BANDS:assert filehash(paths[band]['fname'])==HASHES['ordinary'][band]
    with gzip.open(ROOT/'plan/candidates.jsonl.gz','rt') as f:
        groups=[g for line in f if (g:=json.loads(line))['region'].startswith('bridge-')]
    query=[];records=[]
    for g in groups:
        p=g['members'][0]['parameters'];m=p['primary_mass'];q=p['mass_ratio']
        a=(G*m*(1+q)*p['period']**2/(4*np.pi**2))**(1/3)
        t1=p['primary_teff'];t2=t1*p['temperature_ratio']
        log_g1=float(np.log10(gsolar*m/(a*p['radius_primary'])**2));log_g2=float(np.log10(gsolar*m*q/(a*p['radius_secondary'])**2))
        for t,lg in [(t1,log_g1),(t2,log_g2)]:
            query.extend([[t,lg,0.,mu] for mu in (.2,.7,1.)])
        records.append(dict(group_id=g['group_id'],partition=g['partition'],stratum=g['stratum'],T1_K=t1,T2_K=t2,logg_primary_cgs=log_g1,logg_secondary_cgs=log_g2,abundance_dex=0.,atmosphere='ck2004',intensity={}))
    x=InterpQuery(['teffs','loggs','abuns','mus'],np.array(query))
    for band in BANDS:
        table=phoebe.get_passband(band);vals=table.interpolate_imus(x,intens_weighting='energy',atm_extrapolation_method='none',ld_extrapolation_method='none',blending_method='none').get_interpolated_values().reshape(len(groups),6)
        for rec,values in zip(records,vals):
            rec['intensity'][band]=[float(v) if np.isfinite(v) else None for v in values]
    for r in records:r['supported']=all(v is not None and v>0 for arr in r['intensity'].values() for v in arr)
    atomic(ROOT/'plan/bridge-table-probes.jsonl.gz',gzip.compress(b''.join(pack(r)+b'\n' for r in records),mtime=0))
    write(ROOT/'reports/bridge-support.json',dict(table_sha256=HASHES['ordinary'],mu=[.2,.7,1.],method='PHOEBE interpolate_imus, energy weighted, extrapolation disabled for table preflight',probed=len(records),supported=sum(r['supported'] for r in records)))
if __name__=='__main__':
    if not parity():raise SystemExit('No host passed reference parity')
    support()
