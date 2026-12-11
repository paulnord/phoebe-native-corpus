#!/usr/bin/env python3
"""Train one settings-to-curve architecture on one GPU. No implicit sealed access."""
import argparse,json,time
from pathlib import Path
import numpy as np
from conv import Circular,combine,report
from train import Net,fourier_basis,distinct,digest,balanced
import torch
from torch import nn

ARCHES=('dense','wide','circular','deep')
class GPUModel(nn.Module):
    def __init__(self,arch,p,k,seed):
        super().__init__()
        self.arch=arch; self.k=k;self.n=512
        rng=np.random.default_rng(seed)
        if arch=='circular':
            native=Circular(p,rng); w=native.p; self.channels=native.channels
        else:
            width=256 if arch=='wide' else 128
            w=Net('dense' if arch=='dense' else 'residual',p,2*k+1,rng,width).params
            if arch=='deep':
                for i in range(4,16):
                    w[f'l{i}w']=(rng.standard_normal((128,128))*.35*np.sqrt(2/128)).astype(np.float32)
                    w[f'l{i}b']=np.zeros(128,np.float32)
        self.weights=nn.ParameterDict({i:nn.Parameter(torch.from_numpy(a.copy())) for i,a in w.items()})
        if arch=='circular':
            for j in range(5):
                x=np.arange(32*2**j)*2*np.pi/(32*2**j)
                self.register_buffer(f'phase{j}',torch.tensor(np.column_stack((np.sin(x),np.cos(x))),dtype=torch.float32))
        else:self.register_buffer('basis',torch.from_numpy(fourier_basis(512,k)))
    def lin(self,k,x):return x@self.weights[k+'w']+self.weights[k+'b']
    def conv(self,k,y):
        return self.lin(k,torch.cat((y.roll(1,1),y,y.roll(-1,1)),dim=-1))
    def forward(self,x):
        if self.arch=='circular':
            for i in range(3):x=self.lin(f'e{i}',x).relu()
            y=self.lin('seed',x).reshape(len(x),32,48)
            for i in range(5):
                if i:y=torch.stack((y,.5*(y+y.roll(-1,1))),2).flatten(1,2)
                phase=getattr(self,f'phase{i}').expand(len(x),-1,-1)
                z=self.conv(f'c{i}',torch.cat((y,phase),dim=-1))+self.lin(f'm{i}',x)[:,None,:]
                y=self.lin(f's{i}',y)+self.conv(f'r{i}',z.relu())
            return 1+self.lin('out',y).squeeze(-1)
        y=self.lin('stem',x).relu()
        if self.arch=='dense':
            for i in range(2):y=self.lin(f'l{i}',y).relu()
        else:
            for i in range(8 if self.arch=='deep' else 2):
                y=y+self.lin(f'l{2*i+1}',self.lin(f'l{2*i}',y).relu())
        return 1+self.lin('head',y)@self.basis

def gpu(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise SystemExit('CUDA/ROCm device not available in this PyTorch environment; refusing CPU fallback.')
    d=torch.device(device)
    if d.type not in ('cuda','cpu'):raise SystemExit('Use cuda:N (or cpu for smoke tests)')
    if d.type=='cuda':torch.cuda.set_device(d)
    # Keep FP32 for the initial comparison.
    torch.set_float32_matmul_precision('highest')
    return d

def per_curve(pred,target):
    e=pred-target; de=e-e.roll(1,1)
    w=1+2*((target-target.roll(1,1)).abs()/(.002+(target.amax(1)-target.amin(1))[:,None]/40)).clamp_max(2)
    return (w*e.square()+.20*de.square()).mean(1)

def one_batch(model,x,cohorts,ii,device,opt=None):
    curve=model(x[ii])
    loss=torch.zeros((),device=device)
    for lo,hi,y in cohorts:
        sel=np.flatnonzero((ii>=lo)&(ii<hi))
        if not len(sel):continue
        tgt=y[ii[sel]-lo]; stride=512//tgt.shape[1]
        loss=loss+per_curve(curve[sel,::stride],tgt).sum()/len(ii)
    if opt is not None:
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),5)
        opt.step()
    return curve

def tensor_cohorts(data,device):
    return [(lo,hi,torch.as_tensor(y,device=device)) for lo,hi,y in data['cohorts']]

def batch_pred(model,x,batch):
    with torch.no_grad():
        return torch.cat([model(x[i:i+batch]) for i in range(0,len(x),batch)])

def save_weights(path,model,t,v,xm,xs,k,arch):
    np.savez(path,**{name:x.detach().cpu().numpy() for name,x in model.weights.items()},
             features=t['feature_names'],encoding_sha256=t['encoding_sha256'],xm=xm,xs=xs,
             order=k,architecture=arch,train_ids=t['curve_id'],val_ids=v['curve_id'],
             train_groups=np.unique(t['group']),val_groups=np.unique(v['group']))

def run(a):
    device=gpu(a.device)
    t=combine(a.train,'train',512); v=combine(a.validation,'validation',512)
    distinct(t,v)
    for k in ('feature_names','encoding_sha256'):
        if not np.array_equal(t[k],v[k]):raise ValueError('Train and validation feature schemas differ')
    if a.arch!='circular' and any(a.harmonics>=y.shape[1]/2 for _,_,y in t['cohorts']+v['cohorts']):
        raise ValueError('Harmonics must be below Nyquist on every compared native phase grid')
    a.out.mkdir(exist_ok=False,parents=True)
    rng=np.random.default_rng(a.seed)
    xm=t['x'].mean(0); sd=t['x'].std(0); xs=np.where(sd>1e-7,sd,1)
    tx=torch.as_tensor((t['x']-xm)/xs,device=device)
    vx=torch.as_tensor((v['x']-xm)/xs,device=device)
    tc=tensor_cohorts(t,device); vc=tensor_cohorts(v,device)
    tprob=balanced(t); vp=balanced(v)
    model=GPUModel(a.arch,tx.shape[1],a.harmonics,a.seed).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-5)
    best=float('inf'); history=[]; start=time.perf_counter()
    for epoch in range(a.epochs):
        for _ in range((len(tx)+a.batch-1)//a.batch):
            ids=rng.choice(len(tx),size=min(a.batch,len(tx)),p=tprob)
            one_batch(model,tx,tc,ids,device,opt)
        p=batch_pred(model,vx,a.batch)
        losses=np.concatenate([per_curve(p[lo:hi,::512//y.shape[1]],y).cpu().numpy() for lo,hi,y in vc])
        vloss=float(vp@losses)
        if not np.isfinite(vloss):raise RuntimeError('Nonfinite validation loss')
        history.append(vloss); print(f'{a.arch} epoch {epoch+1}: {vloss:.8g}',flush=True)
        if vloss<best:
            best=vloss; be=epoch; preds=p.cpu().numpy()
            save_weights(a.out/'weights.npz',model,t,v,xm,xs,a.harmonics,a.arch)
        if epoch-be>=a.patience:break
    d=dict(architecture=a.arch,parameter_count=sum(p.numel() for p in model.parameters()),
           seed=a.seed,device=str(device),torch=torch.__version__,best_epoch=be+1,selection_loss=best,
           history=history,seconds=time.perf_counter()-start,validation=report(preds,v),
           training_sha256=[digest(p) for p in a.train],validation_sha256=[digest(p) for p in a.validation])
    (a.out/'validation.json').write_text(json.dumps(d,indent=2)+'\n')

def score(a):
    device=gpu(a.device)
    d=combine(a.sealed,'sealed',512)
    with np.load(a.weights,allow_pickle=False) as w:
        if not np.array_equal(w['features'],d['feature_names']) or w['encoding_sha256']!=d['encoding_sha256']:
            raise ValueError('Sealed feature schema differs')
        for field,keys in [('group',('train_groups','val_groups')),('curve_id',('train_ids','val_ids'))]:
            if any(set(d[field])&set(w[k]) for k in keys):raise ValueError(f'Sealed {field} overlap')
        model=GPUModel(str(w['architecture'].item()),d['x'].shape[1],int(w['order']),0).to(device)
        with torch.no_grad():
            for k,z in model.weights.items():z.copy_(torch.as_tensor(w[k],device=device))
        x=torch.as_tensor((d['x']-w['xm'])/w['xs'],device=device)
    p=batch_pred(model,x,a.batch).cpu().numpy()
    result={'weights_sha256':digest(a.weights),'sealed_sha256':[digest(p) for p in a.sealed],
            'sealed':report(p,d)}
    with a.out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')

def smoke(a):
    device=gpu(a.device);rng=np.random.default_rng(1)
    x=torch.as_tensor(rng.random((2,5)).astype(np.float32),device=device)
    for arch in ARCHES:
        m=GPUModel(arch,5,16,42).to(device)
        opt=torch.optim.AdamW(m.parameters(),lr=.001)
        p=m(x)
        if p.shape!=(2,512) or not torch.isfinite(p).all():raise RuntimeError('Invalid output')
        if arch=='circular':
            n=Circular(5,np.random.default_rng(42))
            np.testing.assert_allclose(p.detach().cpu().numpy(),n.run(x.cpu().numpy()),rtol=2e-5,atol=2e-6)
        before=m.weights[next(iter(m.weights))].detach().clone()
        loss=per_curve(p,torch.ones_like(p)).mean();loss.backward();opt.step()
        if torch.equal(before,m.weights[next(iter(m.weights))]):raise RuntimeError('Optimizer did not update')
        print(arch,sum(w.numel() for w in m.parameters()),p.shape,str(device),'PASS')
    if device.type=='cuda':torch.cuda.synchronize(device)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    t=sub.add_parser('train'); s=sub.add_parser('score-sealed'); sm=sub.add_parser('smoke')
    for c in (t,s,sm):c.add_argument('--device',default='cuda:0')
    for c in (t,s):
        c.add_argument('--out',type=Path,required=True);c.add_argument('--batch',type=int,default=32)
    for name in ('train','validation'):t.add_argument('--'+name,type=Path,required=True,action='append')
    t.add_argument('--arch',choices=ARCHES,required=True);t.add_argument('--harmonics',type=int,default=63)
    t.add_argument('--epochs',type=int,default=60);t.add_argument('--patience',type=int,default=10)
    t.add_argument('--seed',type=int,default=42);t.add_argument('--lr',type=float,default=.0007)
    s.add_argument('--weights',type=Path,required=True);s.add_argument('--sealed',type=Path,required=True,action='append')
    a=p.parse_args()
    if getattr(a,'batch',1)<1:p.error('positive batch required')
    if a.cmd=='train':
        if min(a.epochs,a.patience,a.harmonics)<1 or not a.harmonics<256:p.error('invalid training options')
        run(a)
    elif a.cmd=='score-sealed':score(a)
    else:smoke(a)

if __name__=='__main__':main()
