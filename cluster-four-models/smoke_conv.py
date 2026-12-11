"""Numerical derivative and whole-curve trainer smoke tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from conv import Circular,errgrad
from train import fft_targets
from smoke_test import cli

def main():
    rng=np.random.default_rng(21)
    x=rng.normal(size=(2,4)).astype(np.float32)
    wide=Circular(4,rng)
    assert wide.run(x).shape==(2,512)
    print('Default model:',sum(w.size for w in wide.p.values()),'parameters, 512 direct flux outputs')
    m=Circular(4,rng,width=10,channels=(8,6,4),base=8)
    z,b=m.run(x,True)
    goal=rng.normal(size=z.shape).astype(np.float32)/10;g=b(goal)
    # Premultiply by a fixed cotangent and compare a central difference.
    for key in ['e0w','seedw','c0w','r1w','m1w','s2w','c2w','outw','outb']:
        idx=np.unravel_index(np.argmax(abs(g[key])),g[key].shape)
        w=m.p[key];k=w[idx].copy();w[idx]=k+.001
        hi=np.sum((m.run(x)-1)*goal);w[idx]=k-.001
        lo=np.sum((m.run(x)-1)*goal);w[idx]=k
        assert abs((hi-lo)/.002-g[key][idx])<3e-4,(key,(hi-lo)/.002,g[key][idx])
    d={'cohorts':[(0,1,np.ones((1,8),np.float32)),(1,2,np.ones((1,16),np.float32))]}
    _,g=errgrad(z,d,np.array([0,1]))
    assert not g[0,1::4].any() and not g[1,1::2].any()
    assert g[0,::4].any() and g[1,::2].any()
    with TemporaryDirectory() as td:
        temp=Path(td)
        def data(split,start,count,n):
            p=np.arange(n)/n
            z=rng.uniform(.1,1,count)
            flux=(1+.10*z[:,None]*np.cos(2*np.pi*p)+.035*np.sin(4*np.pi*p)).astype(np.float32)
            flux/=np.median(flux,axis=1,keepdims=True)
            ids=np.arange(start,start+count)
            path=temp/(split+str(start)+'-'+str(n)+'.npz')
            np.savez(path,x=z[:,None],flux=flux,phase=p,coef=fft_targets(flux,6),
                    curve_id=np.array([f'c{i}' for i in ids]),group=np.array([f'g{i//2}' for i in ids]),
                    stratum=np.array(['A']*count),feature_names=['signal'],role=split,
                    eligible=np.ones(count,dtype=bool),encoding_sha256='f'*64)
            return path
        t1=data('train',0,40,16); t2=data('train',40,40,32); v=data('validation',80,24,32)
        s=data('sealed',104,10,32); leak=data('sealed',4,10,32)
        out=temp/'fit'
        print(cli('conv.py','train','--train',t1,'--train',t2,'--validation',v,
             '--out',out,'--base',8,'--channels',12,10,8,'--width',24,'--batch',12,'--epochs',16))
        log=json.loads((out/'validation.json').read_text())
        assert log['selection_loss'] < log['history'][0]*.55,log['history']
        cli('conv.py','score-sealed','--weights',out/'weights.npz','--sealed',s,'--out',temp/'score.json')
        cli('conv.py','score-sealed','--weights',out/'weights.npz','--sealed',leak,'--out',temp/'leak.json',
            good=False,error='Sealed group overlap')
    print('PASS: circular decoder, numerical gradients, mixed native grids, split isolation')
if __name__=='__main__':main()
