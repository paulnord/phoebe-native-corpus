#!/usr/bin/env python3
"""Two CPU Fourier surrogates. Train/validation and sealed scoring are separate."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def fourier_basis(n, k):
    t = 2*np.pi*np.arange(n)/n
    return np.column_stack([np.ones(n), np.cos(t[:, None]*np.arange(1,k+1)),
                            np.sin(t[:, None]*np.arange(1,k+1))]).astype(np.float32).T

def fft_targets(flux, k):
    if not 1 <= k < flux.shape[-1]/2:
        raise ValueError("Harmonics must be strictly below Nyquist")
    f = np.fft.rfft(flux, axis=-1)/flux.shape[-1]
    return np.concatenate((f[..., :1].real, 2*f[..., 1:k+1].real,
                           -2*f[..., 1:k+1].imag), axis=-1).astype(np.float32)

def read(path, allowed):
    keys = ('x','coef','flux','phase','curve_id','group','stratum','feature_names','role','eligible','encoding_sha256')
    with np.load(path, allow_pickle=False) as f:
        d = {s:f[s] for s in keys}
    if d['role'].ndim or str(d['role'].item()) != allowed:
        raise ValueError(f"{path}: expected {allowed} (never relabel a sealed set)")
    for s in ('x','coef','flux','phase'):
        d[s] = d[s].astype(np.float32)
        if not np.isfinite(d[s]).all(): raise ValueError(f"{path}: nonfinite {s}")
    sha=str(d['encoding_sha256'].item())
    if len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):
        raise ValueError(f'{path}: missing feature schema SHA-256')
    n = len(d['x'])
    if (not n or d['x'].ndim != 2 or d['coef'].ndim != 2 or
        d['flux'].ndim != 2 or d['coef'].shape[1] < 3 or d['coef'].shape[1]%2 != 1 or
        any(len(d[s]) != n for s in ('coef','flux','curve_id','group','stratum','eligible'))):
        raise ValueError(f"{path}: invalid row count or shape")
    for s in ('curve_id','group','stratum','feature_names'):
        if d[s].dtype.kind != 'U' or d[s].ndim != 1 or np.any(d[s]==''):
            raise ValueError(f"{path}: {s} must contain nonempty Unicode IDs")
    if len(set(d['curve_id'])) != n or len(set(d['feature_names'])) != d['x'].shape[1] or len(d['feature_names']) != d['x'].shape[1]:
        raise ValueError(f"{path}: duplicate IDs or feature mismatch")
    if d['eligible'].dtype != np.bool_ or d['eligible'].shape != (n,) or not d['eligible'].all():
        raise ValueError(f"{path}: unresolved/ineligible rows are not accepted")
    m = d['flux'].shape[1]; k=(d['coef'].shape[1]-1)//2
    if k >= m/2 or d['phase'].shape != (m,) or not np.allclose(d['phase'], np.arange(m)/m, rtol=0, atol=5e-8):
        raise ValueError(f"{path}: expected phase zero first and a full uniform [0,1) grid, no duplicate endpoint")
    if np.any(d['flux'] <= 0) or not np.allclose(np.median(d['flux'],axis=1),1,rtol=0,atol=1e-4):
        raise ValueError(f"{path}: expected positive, median-normalized native flux")
    if not np.allclose(d['coef'], fft_targets(d['flux'],k), rtol=1e-4,atol=2e-6):
        raise ValueError(f"{path}: provided coefficients disagree with the native FFT convention")
    return d

def balanced(d):
    """Equal stratum -> equal canonical group inside stratum -> equal row."""
    cells = {}
    for j,(s,g) in enumerate(zip(d['stratum'],d['group'])):
        cells.setdefault(str(s),{}).setdefault(str(g),[]).append(j)
    p=np.zeros(len(d['x']))
    for groups in cells.values():
        for inds in groups.values():
            p[inds] = 1/(len(cells)*len(groups)*len(inds))
    return p/p.sum()

class Net:
    def __init__(self, arch, p, q, rng, width=None):
        self.params={}; self.arch=arch; self.w=width or (128 if arch=='dense' else 256)
        def linear(name, ni, no, scale=1):
            self.params[name+'w']=(rng.standard_normal((ni,no))*scale*np.sqrt(2/ni)).astype(np.float32)
            self.params[name+'b']=np.zeros(no,dtype=np.float32)
        linear('stem',p,self.w)
        for i in range(2 if arch=='dense' else 4):
            linear(f'l{i}',self.w,self.w, 1 if arch=='dense' else .35)
        linear('head',self.w,q,.05)

    def run(self, x, backward=False):
        p=self.params; tape=[]
        def lin(name,x): return x@p[name+'w']+p[name+'b']
        z=lin('stem',x); y=np.maximum(z,0)
        for i in range(2):
            u=y
            if self.arch=='dense':
                a=f'l{i}'; z1=lin(a,u); y=np.maximum(z1,0); tape.append((a,u,z1))
            else:
                a,b=f'l{2*i}',f'l{2*i+1}'
                z1=lin(a,u); v=np.maximum(z1,0); y=u+lin(b,v)
                tape.append((a,b,u,z1,v))
        out=lin('head',y)
        if not backward:return out
        def grad(g):
            result={}
            def rev(name,h,dy):
                result[name+'w']=h.T@dy; result[name+'b']=dy.sum(0)
                return dy@p[name+'w'].T
            dy=rev('head',y,g)
            for entry in reversed(tape):
                if self.arch=='dense':
                    a,u,z1=entry; dy=rev(a,u,dy*(z1>0))
                else:
                    a,b,u,z1,v=entry; dy=dy+rev(a,u,rev(b,v,dy)*(z1>0))
            rev('stem',x,dy*(z>0))
            return result
        return out,grad

def error_summary(ref, pred):
    e=pred-ref
    per_rms=np.sqrt(np.mean(e*e,axis=1))
    per_max=np.max(abs(e),axis=1)
    minerr=abs(pred.min(axis=1)-ref.min(axis=1))
    edge=np.max(abs((np.roll(pred,-1,axis=1)-pred)-
                   (np.roll(ref,-1,axis=1)-ref)),axis=1)
    return {"n":len(ref),"rms_p50":float(np.median(per_rms)),"rms_p95":float(np.quantile(per_rms,.95)),
            "max_error_worst":float(max(per_max)), "orbital_minimum_error_p95":float(np.quantile(minerr,.95)),
            "phase_step_error_p95":float(np.quantile(edge,.95)),
            "nonpositive_curves":int(np.sum(np.min(pred,axis=1)<=0))}

def metrics(d, coeff):
    k=(coeff.shape[1]-1)//2; basis=fourier_basis(d['flux'].shape[1],k)
    pred=coeff@basis; ref=d['flux']; floor=d['coef']@basis
    return {'model':error_summary(ref,pred),'exact_fft':error_summary(ref,floor),
            'strata':{str(s):{'model':error_summary(ref[d['stratum']==s],pred[d['stratum']==s]),
                              'exact_fft':error_summary(ref[d['stratum']==s],floor[d['stratum']==s])}
                      for s in np.unique(d['stratum'])}}

def same_features(a,b):
    if not np.array_equal(a['feature_names'], b['feature_names']) or a['coef'].shape[1]!=b['coef'].shape[1] or a['encoding_sha256']!=b['encoding_sha256']:
        raise ValueError("Input feature order or Fourier output size changed")

def distinct(a,b):
    if any(set(a[s]) & set(b[s]) for s in ('group','curve_id')):
        raise ValueError("Split leakage: shared canonical group or curve ID")

def train(a):
    t=read(a.train,'train'); v=read(a.validation,'validation')
    same_features(t,v); distinct(t,v)
    a.out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(a.seed)
    xm=t['x'].mean(0); xs=t['x'].std(0); xs=np.where(xs>1e-7,xs,1)
    ym=t['coef'].mean(0)
    x=(t['x']-xm)/xs; xv=(v['x']-xm)/xs
    p=balanced(t); pv=balanced(v)
    net=Net(a.arch,x.shape[1],t['coef'].shape[1],rng,a.width)
    mom={s:np.zeros_like(y) for s,y in net.params.items()}
    var={s:np.zeros_like(y) for s,y in net.params.items()}
    k=(len(ym)-1)//2
    b=fourier_basis(t['flux'].shape[1],k); bv=fourier_basis(v['flux'].shape[1],k)
    db=b-np.roll(b,1,axis=1)
    wt=(1+2*np.minimum(abs(np.roll(t['flux'],1,axis=1)-t['flux'])/(.002+np.ptp(t['flux'],axis=1)[:,None]/40),2)).astype(np.float32)
    vt=(1+2*np.minimum(abs(np.roll(v['flux'],1,axis=1)-v['flux'])/(.002+np.ptp(v['flux'],axis=1)[:,None]/40),2)).astype(np.float32)
    best=np.inf; bestv=None; history=[]; step=0
    for ep in range(a.epochs):
        for j in range((len(x)+a.batch-1)//a.batch):
            ii=rng.choice(len(x),size=min(a.batch,len(x)),p=p)
            residual,back=net.run(x[ii],True); coeff=residual+ym
            pred=coeff@b; err=pred-t['flux'][ii]
            diff=err-np.roll(err,1,axis=1)
            # Native flux + ingress/egress weighted flux + phase-step and coefficient penalties.
            scale=2/len(ii)
            dc=scale*((wt[ii]*err)@b.T/b.shape[1] + .20*diff@db.T/b.shape[1] +
                      .10*(coeff-t['coef'][ii])/len(ym))
            g=back(dc); step+=1
            for s,y in net.params.items():
                g[s]=np.clip(g[s],-3,3)
                mom[s]=.9*mom[s]+.1*g[s]; var[s]=.999*var[s]+.001*g[s]**2
                y-=a.lr*(mom[s]/(1-.9**step))/(np.sqrt(var[s]/(1-.999**step))+1e-8)
        vc=net.run(xv)+ym
        # Same physics-facing validation objective for both models.
        dv=vc@bv-v['flux']; de=dv-np.roll(dv,1,axis=1)
        score=float(pv@(np.mean(vt*dv**2+.20*de**2,axis=1)+.10*np.mean((vc-v['coef'])**2,axis=1)))
        if not np.isfinite(score): raise ValueError("Nonfinite optimization result")
        history.append(score)
        if score<best:
            best=score; be=ep; bestv=vc.copy()
            np.savez(a.out/'weights.npz',**net.params,xm=xm,xs=xs,ym=ym,features=t['feature_names'],
                     train_groups=np.unique(t['group']), val_groups=np.unique(v['group']),
                     train_ids=t['curve_id'], val_ids=v['curve_id'],encoding_sha256=t['encoding_sha256'],arch=a.arch,width=net.w)
        if ep-be>=a.patience: break
    out={'architecture':a.arch,'width':net.w,'parameters':sum(x.size for x in net.params.values()),
         'harmonics':k,'seed':a.seed,'training_rows':len(x),'validation_rows':len(xv),
         'epochs':len(history),'best_epoch':be+1,'selection_loss':best,'history':history,
         'train_sha256':digest(a.train),'validation_sha256':digest(a.validation),
         'validation':metrics(v,bestv)}
    (a.out/'validation.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ('architecture','parameters','best_epoch','selection_loss')}))
    return out

def score(a):
    d=read(a.sealed,'sealed')
    with np.load(a.weights,allow_pickle=False) as w:
        if not np.array_equal(w['features'],d['feature_names']) or len(w['ym'])!=d['coef'].shape[1] or w['encoding_sha256']!=d['encoding_sha256']:
            raise ValueError("Sealed features/Fourier targets differ from the frozen candidate")
        for field,keys in [('group',('train_groups','val_groups')),('curve_id',('train_ids','val_ids'))]:
            if any(set(d[field])&set(w[key]) for key in keys): raise ValueError(f"Sealed {field} overlap")
        n=Net(str(w['arch'].item()),d['x'].shape[1],d['coef'].shape[1],np.random.default_rng(0),int(w['width'].item()))
        for key in n.params: n.params[key]=w[key]
        pred=n.run((d['x']-w['xm'])/w['xs'])+w['ym']
    report={'weights_sha256':digest(a.weights),'sealed_sha256':digest(a.sealed),'sealed':metrics(d,pred)}
    with a.out.open('x') as f: json.dump(report,f,indent=2); f.write('\n')
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    tr=sub.add_parser('train')
    for n in ('train','validation','out'):tr.add_argument('--'+n,type=Path,required=True)
    tr.add_argument('--arch',choices=['dense','residual'],required=True)
    tr.add_argument('--width',type=int)
    tr.add_argument('--epochs',type=int,default=80)
    tr.add_argument('--patience',type=int,default=12)
    tr.add_argument('--batch',type=int,default=256)
    tr.add_argument('--lr',type=float,default=.001)
    tr.add_argument('--seed',type=int,default=42)
    sc=sub.add_parser('score-sealed')
    for n in ('weights','sealed','out'):sc.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    if a.cmd=='train':
        if min(a.epochs,a.batch,a.patience,a.width or 1)<=0 or not 0<a.lr<1:
            p.error("Positive width, batch, epochs, patience and learning rate required")
        train(a)
    else: score(a)

if __name__=='__main__':main()
