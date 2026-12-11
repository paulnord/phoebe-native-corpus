"""Characterize native and truncated Fourier curves on their unchanged periodic grid."""
import numpy as np
from common import sha,pack
ORDERS=(16,32,48,63,96,128)
EPS=1e-4
def coefficients(row):
    x=np.asarray(row['phase']);y=np.asarray(row['flux'])
    if not np.array_equal(x,np.arange(512)/512-.5) or len(y)!=512:raise ValueError('FFT grid mismatch')
    coeff=np.fft.rfft(y)/len(y)
    err=float(np.max(np.abs(np.fft.irfft(coeff*512,n=512)-y)))
    if err>2e-12*max(1.,float(max(y))):raise ValueError('Full Fourier series does not reconstruct the curve')
    target=dict(curve_id=row['curve_id'],source_id=row['source_id'],group_id=row['split']['group_id'],partition=row['split']['partition'],
                flux_sha256=row['flux_sha256'],phase_sha256=row['phase_sha256'],n=512,k_min=0,k_max=256,
                real=coeff.real.tolist(),imaginary=coeff.imag.tolist(),full_reconstruction_max_absolute=err)
    target['coeff_sha256']=sha(np.asarray(coeff,dtype='<c16').tobytes())
    return target,coeff
def secondary_phase(row):
    p=row['inputs'];e=p['eccentricity'];w=np.deg2rad(p['omega_deg'])
    def mean(f):
        u=2*np.arctan2(np.sqrt(1-e)*np.sin(f/2),np.sqrt(1+e)*np.cos(f/2))
        return u-e*np.sin(u)
    return float(((mean(1.5*np.pi-w)-mean(.5*np.pi-w))/(2*np.pi))%1)
def event(y,baseline,expected,other,rotated_phase):
    # Search the half-orbit bounded by midpoints with the other conjunction.
    offset=(rotated_phase-expected+.5)%1-.5
    advance=(other-expected)%1
    selected=np.where((offset>=-(1-advance)/2)&(offset<advance/2))[0]
    selected=selected[np.argsort(offset[selected])]
    xx=offset[selected];depth=baseline[selected]-y[selected];j=int(np.argmax(depth))
    peak=float(max(0,depth[j]));detected=bool(peak>=EPS and ((j and depth[j-1]>=EPS) or (j+1<len(depth) and depth[j+1]>=EPS)))
    if not detected:return dict(detected=False,depth=peak,width_cycles=None,timing_phase=None)
    half=peak/2
    lo=hi=j
    while lo>0 and depth[lo-1]>=half:lo-=1
    while hi+1<len(depth) and depth[hi+1]>=half:hi+=1
    left=xx[lo] if lo==0 else np.interp(half,[depth[lo-1],depth[lo]],[xx[lo-1],xx[lo]])
    right=xx[hi] if hi+1==len(depth) else np.interp(half,[depth[hi+1],depth[hi]],[xx[hi+1],xx[hi]])
    return dict(detected=True,depth=peak,width_cycles=float(right-left),timing_phase=float((expected+xx[j])%1))
def morphology(row,coeff,all_orders=True):
    y=np.asarray(row['flux']);phase=np.mod(row['phase'],1.);second=secondary_phase(row)
    if row['inputs']['geometry']=='contact':
        a=np.flatnonzero((phase>.08)&(phase<.42));b=np.flatnonzero((phase>.58)&(phase<.92))
        knots=np.array([a[np.argmax(y[a])],b[np.argmax(y[b])]])
        baseline=np.interp(phase,phase[knots],y[knots],period=1.)
        method='contact photometric minima relative to line joining native quadrature maxima'
    elif 'horizon' in row.get('native_auxiliary',{}):
        baseline=np.asarray(row['native_auxiliary']['horizon']);method='native only_horizon, same normalization and 512 phases'
    else:baseline=None;method='native horizon unavailable'
    def events(w):
        if baseline is None:return None
        return {'primary':event(w,baseline,0.,second,phase),'secondary':event(w,baseline,second,0.,phase)}
    native=events(y)
    out=dict(curve_id=row['curve_id'],source_id=row['source_id'],group_id=row['split']['group_id'],partition=row['split']['partition'],region=row['region'],stratum=row['stratum'],
             geometry=row['inputs']['geometry'],atmosphere=row['inputs']['primary']['atmosphere'],variant=row['variant'],method=method,expected_secondary_phase=second,native=native,orders={})
    if all_orders:
        for order in ORDERS:
            z=coeff.copy();z[order+1:]=0
            pred=np.fft.irfft(z*512,n=512);d=pred-y;pe=events(pred)
            m=dict(rms=float(np.sqrt(np.mean(d*d))),max_absolute=float(np.max(abs(d))),events=pe)
            if native is not None:
                for k in ('primary','secondary'):
                    a,b=native[k],pe[k]
                    m[k]=dict(missed=bool(a['detected'] and not b['detected']),invented=bool(b['detected'] and not a['detected']),
                        depth_error=b['depth']-a['depth'],width_error_cycles=None,timing_error_cycles=None)
                    if a['detected'] and b['detected']:
                        m[k]['width_error_cycles']=b['width_cycles']-a['width_cycles']
                        m[k]['timing_error_cycles']=(b['timing_phase']-a['timing_phase']+.5)%1-.5
            out['orders'][str(order)]=m
    return out
