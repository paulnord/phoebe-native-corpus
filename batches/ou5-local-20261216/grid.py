"""Instant native samples centered on three fixed physical presets. No learned weights."""
import dispatch as d
import sys,os,json
from pathlib import Path
def generate():
    lab=Path(os.environ['LAB'])
    # Only physical control values. Never load photometry or compare against fitted flux.
    presets=d.read(lab/'site/engine/ou5/manifest.json')
    rows=[]
    for band,entry in presets.items():
        p=entry['params'].copy()
        del p['epoch'],p['model_passband']
        for i in range(-30,31):
            if abs(i)>10 and i%2:continue
            params=dict(p,inclination=round(p['inclination']+i/10,1))
            # The central same-filter comparison already has a 6,000-triangle archive.
            selected=[b for b in d.tables if i or b!=band]
            rows.append(dict(id='grid-%s-%03d'%(band[-1],round(10*params['inclination'])),partition='native_grid',
                             parameters=params,bands=selected,source=band))
    assert len(rows)==len({json.dumps(s['parameters'],sort_keys=True) for s in rows})==123
    d.put('inputs/grid.json',rows)
if __name__=='__main__':
    if sys.argv[1]=='design':generate()
    elif sys.argv[1]=='run':
        d.design=d.read('inputs/grid.json')
        d.dispatch('native_grid')
