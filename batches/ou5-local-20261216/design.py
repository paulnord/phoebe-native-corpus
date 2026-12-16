"""Synthetic local detached, circular, strongly irradiated sdO calibration. No light curves as inputs."""
import json, numpy as np
from pathlib import Path
from itertools import product
base=dict(irradiation=True,distortion=True,hot_atmosphere='tmap_sdO',companion_atmosphere='ck2004')
axes=dict(inclination=[79.,80.5,82.,83.5,85.],radius_primary=[.036,.040,.044],radius_secondary=[.282,.29,.296],
          primary_mass=[.46,.50,.54],mass_ratio=[.43,.46,.49],period=[.355,.364,.373],
          primary_teff=[65000.,67000.,69000.],temperature_ratio=[.065,.069,.073],hot_loghefrac=[-1.08,-.97,-.86])
center={k:v[len(v)//2] for k,v in axes.items()}
levels=[.6,.8,1.]
def put(f,data):Path('inputs/'+f+'.json').write_text(json.dumps(data,indent=2)+'\n')
put('axes',dict(center=center,axes=axes,levels=levels,fixed=base))
sets=[]
def add(part,**kw):
    sets.append(dict(id=part+'-%03d'%len(sets),partition=part,parameters=dict(base,**{**center,**kw})))
for h in levels:
    add('train',hot_efficiency=h)
    for k,grid in axes.items():
        for x in grid:
            if x!=center[k]:add('train',hot_efficiency=h,**{k:x})
for stage,n,seed in [('development',36,271828),('test',48,20261216)]:
    g=np.random.default_rng(seed)
    for j in range(n):
        # Exercise multiple simultaneous edits and isolated slider changes.
        cols=list(axes) if j%3 else [list(axes)[(j//3)%len(axes)]]
        add(stage,hot_efficiency=float(g.uniform(.6,1)),**{k:float(g.uniform(axes[k][0],axes[k][-1])) for k in cols})
assert len({json.dumps(s['parameters'],sort_keys=True) for s in sets})==len(sets)
put('design',sets)
put('common',sets[21])
