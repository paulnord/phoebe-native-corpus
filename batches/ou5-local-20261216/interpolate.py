"""Local axis interpolation with optional phase registration at approximate eclipse contacts."""
from dispatch import read,put,check,design,tables,sha
from events import morphology,compare_events,GRID,np
from pathlib import Path
import datetime,csv,sys
cfg=read('inputs/axes.json')
axes,center,levels=map(cfg.get,['axes','center','levels'])
train=[row for row in design if row['partition']=='train']
size=len(train)//len(levels)
assert size==21
def target(row):
    f=Path('checkpoint')/(row['id']+'.npz')
    if not f.is_file():
        assert f.with_suffix('.failure.json').is_file()
        return
    raw=check(f,row)
    return raw/np.median(raw,axis=1,keepdims=True)
def nodes(p):
    a,b=p['radius_primary'],p['radius_secondary']
    cos2=np.cos(np.deg2rad(p['inclination']))**2
    def contact(r):return np.arcsin(np.sqrt((r**2-cos2)/(1-cos2)))/(2*np.pi)
    return np.array([0.,contact(b-a),contact(b+a),.25])
def interpolate(x,z):
    # Periodic piecewise cubic, on the k/512 grid.
    i=np.floor(x).astype(int)
    t=x-i
    a,b,c,d=[z[:,(i+k)%512] for k in [-1,0,1,2]]
    return b+.5*t*(c-a+t*(2*a-5*b+4*c-d+t*(3*(b-c)+d-a)))
def weights(value,grid):
    # Three neighboring Lagrange nodes. No extrapolation.
    assert grid[0]<=value<=grid[-1]
    i=0 if len(grid)==3 else min(2,max(0,int(np.argmin(np.abs(np.array(grid)-value)))-1))
    out=[0.]*len(grid)
    for k in range(i,i+3):
        w=1.
        for j in range(i,i+3):
            if k!=j:w*=(value-grid[j])/(grid[k]-grid[j])
        out[k]=w
    return out
def mix(p):
    terms=[1.]
    for k,axis in axes.items():
        for v,w in zip(axis,weights(p[k],axis)):
            if v!=center[k]:
                terms.append(w)
                terms[0]-=w
    return np.outer(weights(p['hot_efficiency'],levels),terms).reshape(-1)
def predict(cal,p,method):
    registered,transform=method.split('-')
    fwd,inv={'flux':(lambda a:a,lambda a:a),'log':(np.log,np.exp),
             'soft':(lambda a:np.arcsinh(a/.03),lambda a:.03*np.sinh(a))}[transform]
    u=abs(GRID)
    dist=np.minimum(u,.5-u)
    out=np.zeros(cal.shape[1:],float)
    for j,w in enumerate(mix(p)):
        if abs(w)<1.e-13:continue
        source=train[j]['parameters']
        v=fwd(cal[j])
        if registered=='contacts':
            at=np.interp(dist,nodes(p),nodes(source))
            phases=np.sign(GRID)*np.where(u<=.25,at,.5-at)
            v=interpolate((phases+.5)*512,v)
        out+=w*v
    y=inv(out)
    return y/np.median(y,axis=1,keepdims=True)
def csvfile(f,rows):
    with open(f,'w') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def events(truth,pred,band,k,method):
    ok=bool(np.all(np.isfinite(pred)&(pred>0)))
    m=compare_events(morphology(truth,.5),morphology(pred,.5) if ok else [(0,None,None)]*2)
    return dict(band=band,id=k,method=method,valid=ok,rms=float(np.mean((pred-truth)**2)**.5) if ok else '',**m)
def assess(rows,count):
    valid=[r for r in rows if r['valid']]
    errors=[r['rms'] for r in valid]
    s=dict(band=rows[0]['band'],method=rows[0]['method'],attempts=count,complete=len(rows),returned=len(valid),
           median=float(np.median(errors)) if valid else None,p95=float(np.quantile(errors,.95)) if valid else None)
    accepted=len(valid)==len(rows) and len(rows)>=30 and s['median']<=.007 and s['p95']<=.015
    reasons=[] if accepted else ['coverage or RMS']
    for k in ('primary','secondary'):
        for key,flag in [('missed','missed'),('false','invented'),('matched','matched')]:
            n=sum(r[k+'_flag']==flag for r in valid)
            s[k+'_'+key]=n
            if key!='matched' and n>.05*len(rows):reasons.append(k+' '+key)
        for key,tol in [('depth',.03),('timing',2/512),('width',2/512)]:
            values=[r[k+'_'+key+'_abs'] for r in valid if r[k+'_'+key+'_abs']!='']
            val=float(np.mean(values)) if values else None
            s[k+'_'+key+'_mae']=val
            s[k+'_'+key+'_p95']=float(np.quantile(values,.95)) if values else None
            if val is not None and val>tol:reasons.append(k+' '+key)
    s['accepted']=not reasons
    s['reasons']=', '.join(reasons)
    return s
def run(stage):
    if stage=='development':
        assert not Path('freeze.json').exists() and not list(Path('checkpoint').glob('test-*'))
        cal=np.array([target(row) for row in train],dtype='<f4')
        assert cal.shape==(63,len(tables),512)
        np.save('calibration.npy',cal)
        methods=[a+'-'+b for a in ['fixed','contacts'] for b in ['log','flux','soft']]
    else:
        assert stage=='test'
        lock=read('freeze.json')
        for f,h in lock['files'].items():assert sha(f)==h
        cal=np.load('calibration.npy')
        methods=sorted(set(lock['selected'].values()))
    cal=cal.astype(float)
    rows=[]
    sample=[r for r in design if r['partition']==stage]
    for row in sample:
        y=target(row)
        if y is None:continue
        for method in methods:
            pred=predict(cal,row['parameters'],method)
            for b,name in enumerate(tables):
                if stage=='test' and method!=lock['selected'].get(name):continue
                rows.append(events(y[b],pred[b],name,row['id'],method))
    summary=[]; selected={}
    for b,name in enumerate(tables):
        for method in methods:
            if stage=='test' and method!=lock['selected'].get(name):continue
            s=assess([r for r in rows if r['band']==name and r['method']==method],len(sample))
            summary.append(s)
        permitted=[r for r in summary if r['band']==name and r['accepted']]
        if permitted:selected[name]=min(permitted,key=lambda s:s['p95'])['method']
    if rows:csvfile(stage+'-curves.csv',rows)
    if summary:csvfile(stage+'-scores.csv',summary)
    put(stage+'-methods.json',selected)
    print(stage,selected)
def freeze():
    files=['design.sha256','inputs/axes.json','inputs/design.json','inputs/pilot.json','inputs/tables.json','calibration.npy','interpolate.py','events.py','dispatch.py','protocol.md','prepare-receipts.json','development-methods.json','development-scores.csv','development-curves.csv']
    assert not Path('freeze.json').exists() and not list(Path('checkpoint').glob('test-*'))
    assert read('development-methods.json')
    put('freeze.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files={f:sha(f) for f in files},selected=read('development-methods.json')))
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:run(sys.argv[1])
