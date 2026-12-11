#!/usr/bin/env python3
"""Settings-only deep conditional circular decoder; no spectrum or observed flux as input."""
import argparse, json
from pathlib import Path
import numpy as np
from train import balanced, digest, error_summary, read, distinct, same_features

class Circular:
    def __init__(self,ninput,rng,width=256,channels=(48,48,40,32,24),base=32):
        self.p={}; self.width=width; self.channels=tuple(channels); self.base=base
        self.n=base*2**(len(channels)-1)
        def init(k,ni,no,scale=1):
            self.p[k+'w']=(rng.standard_normal((ni,no))*np.sqrt(2/ni)*scale).astype(np.float32)
            self.p[k+'b']=np.zeros(no,dtype=np.float32)
        for i in range(3):init(f'e{i}',ninput if i==0 else width,width)
        init('seed',width,base*channels[0],.35)
        for i,nc in enumerate(channels):
            prev=channels[max(0,i-1)]
            init(f'c{i}',3*(prev+2),nc,.65)
            init(f'm{i}',width,nc,.3)
            init(f'r{i}',3*nc,nc,.15)
            init(f's{i}',prev,nc,.65)
        init('out',channels[-1],1,.04)

    def run(self,x,back=False):
        p=self.p; grad={}
        def linear(k,a):
            y=a@p[k+'w']+p[k+'b']
            def undo(g):
                aa=a.reshape(-1,a.shape[-1]); gg=g.reshape(-1,g.shape[-1])
                grad[k+'w']=aa.T@gg; grad[k+'b']=gg.sum(0)
                return g@p[k+'w'].T
            return y, undo
        def conv(k,a):
            n=a.shape[-1]
            u=np.concatenate((np.roll(a,1,axis=1),a,np.roll(a,-1,axis=1)),axis=2)
            y,rev=linear(k,u)
            def undo(g):
                L,M,R=np.split(rev(g),[n,2*n],axis=2)
                return np.roll(L,-1,axis=1)+M+np.roll(R,1,axis=1)
            return y,undo
        acts=[]
        ctx=x
        for i in range(3):
            z,rev=linear(f'e{i}',ctx)
            ctx=np.maximum(z,0)
            if back:acts.append((z,rev))
        y,seed=linear('seed',ctx); y=y.reshape(len(x),self.base,self.channels[0])
        steps=[]
        for i,nc in enumerate(self.channels):
            if i:
                old=y; y=np.empty((len(x),old.shape[1]*2,old.shape[2]),dtype=np.float32)
                y[:,::2]=old; y[:,1::2]=.5*(old+np.roll(old,-1,axis=1))
            n=y.shape[1]
            theta=np.arange(n)*2*np.pi/n
            phase=np.broadcast_to(np.column_stack((np.sin(theta),np.cos(theta))).astype(np.float32),(len(x),n,2))
            z,conv1=conv(f'c{i}',np.concatenate((y,phase),axis=2))
            modulation,mod=linear(f'm{i}',ctx)
            h=z+modulation[:,None,:]
            r,conv2=conv(f'r{i}',np.maximum(h,0))
            skip,skiprev=linear(f's{i}',y)
            y=skip+r
            if back:steps.append((i,h,conv1,conv2,mod,skiprev))
        z,head=linear('out',y); out=1+z[:,:,0]
        if not back:return out
        def backward(g):
            dy=head(g[:,:,None])
            dc=np.zeros_like(ctx)
            for i,h,conv1,conv2,mod,skiprev in reversed(steps):
                dh=conv2(dy)*(h>0); dc+=mod(dh.sum(1))
                dy=skiprev(dy)+conv1(dh)[:,:,:-2]
                if i:
                    odd=dy[:,1::2];dy=dy[:,::2]+.5*(odd+np.roll(odd,1,axis=1))
            dc+=seed(dy.reshape(len(x),-1))
            for z,rev in reversed(acts):
                dc=rev(dc*(z>0))
            return grad
        return out,backward

def combine(paths,role,n):
    ds=[read(p,role) for p in paths]
    for j,d in enumerate(ds):
        if n%d['flux'].shape[1]:
            raise ValueError('Native phase count must divide the output grid; no target interpolation')
        for older in ds[:j]:
            # Related groups may span sample grids within a partition, not two partitions.
            same_features(older,d)
            if set(d['curve_id'])&set(older['curve_id']):raise ValueError('Duplicate curve ID')
    out={k:np.concatenate([d[k] for d in ds]) for k in ('x','curve_id','group','stratum')}
    out.update(feature_names=ds[0]['feature_names'],encoding_sha256=ds[0]['encoding_sha256'])
    off=np.cumsum([0]+[len(d['x']) for d in ds])
    out['cohorts']=[(i,j,d['flux']) for i,j,d in zip(off[:-1],off[1:],ds)]
    return out

def errgrad(pred,d,idx,gain=1.,loss_only=False):
    """Score the whole native curve, on exactly its original sample phases."""
    g=np.zeros_like(pred); per=np.zeros(len(pred))
    for lo,hi,y in d['cohorts']:
        sel=np.flatnonzero((idx>=lo)&(idx<hi))
        if not len(sel):continue
        tgt=y[idx[sel]-lo]; stride=pred.shape[1]//y.shape[1]
        e=pred[sel,::stride]-tgt
        der=e-np.roll(e,1,axis=1)
        w=1+2*np.minimum(abs(tgt-np.roll(tgt,1,axis=1))/(.002+np.ptp(tgt,axis=1)[:,None]/40),2)
        per[sel]=np.mean(w*e**2+.20*der**2,axis=1)
        if not loss_only:
            g[sel,::stride]=(2*gain/(len(pred)*y.shape[1]))*(w*e+.20*(der-np.roll(der,-1,axis=1)))
    return per,g

def report(pred,d):
    vals={}
    for lo,hi,yy in d['cohorts']:
        nn=yy.shape[1]; pr=pred[lo:hi,::pred.shape[1]//nn]
        key=vals.setdefault(str(nn),{'all':[], 'strata':{}})
        key['all'].append((yy,pr))
        for s in np.unique(d['stratum'][lo:hi]):
            test=d['stratum'][lo:hi]==s
            key['strata'].setdefault(str(s),[]).append((yy[test],pr[test]))
    def stat(l):return error_summary(np.concatenate([x for x,_ in l]),np.concatenate([y for _,y in l]))
    return {k:{'all':stat(v['all']),'strata':{s:stat(l) for s,l in v['strata'].items()}} for k,v in vals.items()}

def predict(net,x,batch):
    return np.concatenate([net.run(x[i:i+batch]) for i in range(0,len(x),batch)])

def train(a):
    net=Circular(1,np.random.default_rng(a.seed),a.width,a.channels,a.base)
    t=combine(a.train,'train',net.n);v=combine(a.validation,'validation',net.n); distinct(t,v)
    for k in ('feature_names','encoding_sha256'):
        if not np.array_equal(t[k],v[k]):raise ValueError('feature schema changed')
    a.out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(a.seed); net=Circular(t['x'].shape[1],rng,a.width,a.channels,a.base)
    xm=t['x'].mean(0);xs=np.where(t['x'].std(0)>1e-7,t['x'].std(0),1)
    x=(t['x']-xm)/xs; xv=(v['x']-xm)/xs
    prob=balanced(t);pv=balanced(v)
    m={k:np.zeros_like(z) for k,z in net.p.items()};s={k:np.zeros_like(z) for k,z in net.p.items()}
    best=float('inf');history=[]; j=0
    for ep in range(a.epochs):
        for _ in range((len(x)+a.batch-1)//a.batch):
            ix=rng.choice(len(x),size=min(a.batch,len(x)),p=prob)
            flux,back=net.run(x[ix],True)
            _,dy=errgrad(flux,t,ix); gs=back(dy);j+=1
            for k,param in net.p.items():
                g=np.clip(gs[k],-3,3)
                m[k]=.9*m[k]+.1*g; s[k]=.999*s[k]+.001*g*g
                param-=a.lr*(m[k]/(1-.9**j))/(np.sqrt(s[k]/(1-.999**j))+1e-8)
        pr=predict(net,xv,a.batch); ls=float(pv@errgrad(pr,v,np.arange(len(xv)),loss_only=True)[0])
        if not np.isfinite(ls):raise ValueError('nonfinite validation loss')
        history.append(ls)
        if ls<best:
            best=ls; be=ep; bestp=pr
            np.savez(a.out/'weights.npz',**net.p,xm=xm,xs=xs,features=t['feature_names'],
                     encoding_sha256=t['encoding_sha256'],width=net.width,channels=net.channels,base=net.base,
                     train_groups=np.unique(t['group']),val_groups=np.unique(v['group']),
                     train_ids=t['curve_id'],val_ids=v['curve_id'])
        if ep-be>=a.patience:break
    result=dict(arch='circular',output_phases=net.n,width=net.width,channels=net.channels,
        parameters=sum(z.size for z in net.p.values()),history=history,selection_loss=best,
        best_epoch=be+1, train_inputs=[digest(p) for p in a.train],
        validation_inputs=[digest(p) for p in a.validation],validation=report(bestp,v))
    (a.out/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('parameters','output_phases','best_epoch','selection_loss')}))

def score(a):
    with np.load(a.weights,allow_pickle=False) as w:
        net=Circular(len(w['xm']),np.random.default_rng(0),int(w['width']),tuple(w['channels']),int(w['base']))
        d=combine(a.sealed,'sealed',net.n)
        if not np.array_equal(w['features'],d['feature_names']) or w['encoding_sha256']!=d['encoding_sha256']:
            raise ValueError('Sealed feature schema changed')
        for field,keys in [('group',('train_groups','val_groups')),('curve_id',('train_ids','val_ids'))]:
            if any(set(d[field])&set(w[k]) for k in keys):raise ValueError(f'Sealed {field} overlap')
        for k in net.p:net.p[k]=w[k]
        pr=predict(net,(d['x']-w['xm'])/w['xs'],a.batch)
    result=dict(weights_sha256=digest(a.weights),sealed_inputs=[digest(p) for p in a.sealed],sealed=report(pr,d))
    with a.out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')

def main():
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='cmd',required=True)
    t=sp.add_parser('train');v=sp.add_parser('score-sealed')
    for k in ('train','validation'):t.add_argument('--'+k,action='append',type=Path,required=True)
    v.add_argument('--sealed',action='append',type=Path,required=True)
    v.add_argument('--weights',type=Path,required=True)
    for c in (t,v):c.add_argument('--out',type=Path,required=True);c.add_argument('--batch',type=int,default=32)
    t.add_argument('--width',type=int,default=256)
    t.add_argument('--channels',nargs='+',type=int,default=[48,48,40,32,24])
    t.add_argument('--base',type=int,default=32)
    t.add_argument('--epochs',type=int,default=60)
    t.add_argument('--patience',type=int,default=10)
    t.add_argument('--lr',type=float,default=.0007)
    t.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.batch<=0:p.error('batch must be positive')
    if a.cmd=='train':
        if min(a.epochs,a.width,a.base,a.patience,*a.channels)<=0 or not 0<a.lr<1:p.error('invalid training options')
        train(a)
    else:score(a)

if __name__=='__main__': main()
