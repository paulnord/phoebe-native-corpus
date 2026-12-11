#!/usr/bin/env python3
"""Pack audited, numerically encoded curve records without interpolation."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from train import digest, fft_targets, read

def canonical(phase, flux):
    phase=np.asarray(phase,dtype=float); flux=np.asarray(flux,dtype=float)
    if phase.ndim != 1 or flux.shape != phase.shape or len(phase)<4 or not np.isfinite(phase).all() or not np.isfinite(flux).all():
        raise ValueError("invalid flux or phase array")
    if abs(phase[-1]-phase[0]-1)<1e-9:
        if not np.isclose(flux[-1],flux[0],rtol=1e-6,atol=1e-9):
            raise ValueError("inconsistent repeated endpoint")
        phase=phase[:-1]; flux=flux[:-1]
    n=len(phase)
    u=(phase % 1)*n; ix=np.rint(u).astype(int)
    if not np.allclose(u,ix,rtol=0,atol=2e-6) or len(set(ix % n))!=n:
        raise ValueError("not a complete uniform cycle containing phase zero")
    order=np.argsort(ix%n)
    y=flux[order]
    if np.any(y<=0): raise ValueError("nonpositive native flux")
    return (y/np.median(y)).astype(np.float32)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('records',type=Path); p.add_argument('features',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--role',choices=['train','validation','sealed'],required=True)
    p.add_argument('--harmonics',type=int,required=True)
    a=p.parse_args()
    if a.out.suffix!='.npz' or a.out.exists():p.error("Supply a new .npz output path")
    spec=json.loads(a.features.read_text()); names=spec['feature_names']; zero=spec['phase_zero']
    xs=[];ys=[];ids=[];groups=[];strata=[]
    op=gzip.open if a.records.suffix=='.gz' else open
    with op(a.records,'rt',encoding='utf-8') as f:
        for line in f:
            d=json.loads(line)
            if d['partition']!=a.role: raise ValueError("Expected an already frozen single-split input")
            if d['fft_ready'] is not True or d['replay_ready'] is not True:
                raise ValueError(f"{d['curve_id']}: not audited FFT/replay ready")
            if a.role=='train' and d['training_allowed'] is not True:
                raise ValueError(f"{d['curve_id']}: not allowed in training")
            if d['phase_zero']!=zero: raise ValueError("Mixed phase-zero conventions")
            try:
                vals=[d['features'][n] for n in names]
                if any(not isinstance(v,(int,float)) for v in vals): raise ValueError("unencoded/unknown feature")
                y=canonical(d['phase'],d['flux'])
                if ys and len(y)!=len(ys[0]):raise ValueError("mixed phase counts: export one grid cohort per file")
                for key in ('curve_id','group_id','stratum'):
                    if not isinstance(d[key],str) or not d[key]:raise ValueError(f"missing string {key}")
            except (KeyError,ValueError) as exc:
                raise ValueError(f"{d.get('curve_id')}: {exc}") from exc
            ys.append(y); xs.append(vals); ids.append(d['curve_id']);groups.append(d['group_id']);strata.append(d['stratum'])
    if not ys: raise ValueError("Empty input")
    out=np.asarray(ys); phase=np.arange(out.shape[1])/out.shape[1]
    with a.out.open('xb') as f:
        np.savez_compressed(f,x=np.asarray(xs),coef=fft_targets(out,a.harmonics),flux=out,phase=phase,
                            curve_id=ids,group=groups,stratum=strata,feature_names=names,
                            role=a.role,eligible=np.ones(len(out),dtype=bool),encoding_sha256=digest(a.features))
    try:read(a.out,a.role)
    except Exception:
        a.out.unlink()
        raise
    print(f"{len(out)} {a.role} records, {out.shape[1]} phases, {a.harmonics} harmonics")

if __name__=='__main__':main()
