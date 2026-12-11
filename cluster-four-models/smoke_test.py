"""Reproducible synthetic integration checks, not a PHOEBE quality benchmark."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from train import Net, fourier_basis, fft_targets, balanced
from prepare import canonical

def cli(*args, good=True, error=None):
    r=subprocess.run([sys.executable,*map(str,args)],text=True,capture_output=True)
    assert (r.returncode==0)==good and (error is None or error in r.stderr),r.stdout+r.stderr
    return r.stdout.strip()

def main():
    rng=np.random.default_rng(55)
    b=fourier_basis(64,8)
    z=rng.normal(size=(3,17))
    assert np.allclose(fft_targets(z@b,8),z,atol=6e-7)
    x=rng.uniform(size=(3,4)).astype(np.float32)
    for arch in ('dense','residual'):
        net=Net(arch,4,3,rng,width=10); y,rev=net.run(x,True)
        goal=rng.normal(size=y.shape).astype(np.float32)
        grad=rev(goal)
        for key in ('stemw','l0w','headw','headb'):
            idx=np.unravel_index(np.argmax(abs(grad[key])),grad[key].shape)
            w=net.params[key]
            u=w[idx].copy()
            w[idx]=u+0.0002; plus=np.sum(net.run(x)*goal)
            w[idx]=u-0.0002; minus=np.sum(net.run(x)*goal)
            w[idx]=u
            assert abs((plus-minus)/0.0004-grad[key][idx])<3e-4
    d={'stratum':['grazing']*4+['deep'],'group':['g1','g1','g1','g2','g3'],'x':np.zeros((5,1))}
    assert np.allclose(balanced(d),[1/12]*3+[1/4,1/2])
    f=1+.02*np.sin(2*np.pi*np.arange(64)/64)
    shifted=np.roll(f,32)
    assert np.allclose(canonical(np.linspace(-.5,.5,65),np.r_[shifted,shifted[0]]),f)
    try:canonical(np.linspace(0,.8,64),f)
    except ValueError:pass
    else:raise AssertionError('irregular coverage accepted')
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        (tmp/'features.json').write_text(json.dumps({'feature_names':['value','hot'],'phase_zero':'superior_conjunction'}))
        for split,count,offset in [('train',160,0),('validation',48,160),('sealed',32,208)]:
            rows=[]
            for j in range(offset,offset+count):
                p=j%2
                z=rng.random()
                phase=np.arange(64)/64
                flux=1+.04*z*np.cos(4*np.pi*phase)+.02*(p+.4)*np.sin(2*np.pi*phase)
                rows.append(dict(curve_id=f'c{j}',group_id=f'g{j//2}',stratum=('hot' if p else 'ordinary'),
                    partition=split,fft_ready=True,replay_ready=True,training_allowed=(split=='train'),
                    phase_zero='superior_conjunction',phase=phase.tolist(),flux=flux.tolist(),features={'value':z,'hot':p}))
            (tmp/(split+'.jsonl')).write_text('\n'.join(map(json.dumps,rows)))
            print(cli('prepare.py',tmp/(split+'.jsonl'),tmp/'features.json',
                      tmp/(split+'.npz'),'--role',split,'--harmonics',8))
        for mode in ('dense','residual'):
            print(cli('train.py','train','--arch',mode,'--train',tmp/'train.npz','--validation',
                      tmp/'validation.npz','--out',tmp/mode,'--epochs',18,'--batch',32))
            m=json.loads((tmp/mode/'validation.json').read_text())
            assert m['selection_loss']<m['history'][0]*.35 and m['validation']['exact_fft']['rms_p95']<1e-6
            w=tmp/mode/'weights.npz'
            cli('train.py','score-sealed','--weights',w,'--sealed',tmp/'sealed.npz','--out',tmp/(mode+'-sealed.json'))
            assert json.loads((tmp/(mode+'-sealed.json')).read_text())['sealed']['model']['rms_p95']<.02
            with np.load(tmp/'sealed.npz') as safe:
                leak={s:safe[s] for s in safe.files}
            leak['group'][0]='g0'
            np.savez(tmp/'leak.npz',**leak)
            cli('train.py','score-sealed','--weights',w,'--sealed',tmp/'leak.npz',
                '--out',tmp/'must-not-write.json',good=False,error='Sealed group overlap')
        cli('train.py','train','--arch','dense','--train',tmp/'train.npz','--validation',
            tmp/'sealed.npz','--out',tmp/'must-not-train',good=False,error='expected validation')
    print("PASS: FFT/parity, numerical gradients, balancing, both architectures, frozen scoring and leakage rejection")

if __name__=='__main__': main()
