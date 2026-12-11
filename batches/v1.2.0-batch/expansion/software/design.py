"""Freeze independent Sobol parents, atmosphere pairs, triplets and deterministic reserves."""
from common import *
set_env('ordinary')
import csv, io, math
from collections import Counter, defaultdict
from contextlib import contextmanager
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc
from scipy.optimize import minimize_scalar, brentq
from phoebe.constraints import builtin as roche

BATCH=ROOT.parent
BASE=BATCH.parent/'v1.1.0'
ANCHORS=read(ROOT/'plan/bridge-anchors.json')
BROAD=('broad-detached','broad-contact','broad-semi-primary','broad-semi-secondary','broad-hot')
TARGETED=('m31-overlap','eccentric-grazing')
SCALES=np.array([.18,.13,.18,.085,.085,.10,.10])
def seed(*v):return int(sha('/'.join(map(str,(SEED,*v))).encode())[:8],16)
def uni(lo,hi,x):return float(lo+(hi-lo)*x)
def logu(lo,hi,x):return math.exp(uni(math.log(lo),math.log(hi),x))
def lobe(q,e,star,spin=1.):return float(roche.requiv_L1(q,spin,e,1.,0.,0.,0.,0.,star))
def metric(p,r1,r2):
    v=[p['period'],p['mass_ratio'],p['primary_mass'],p['primary_teff'],p['primary_teff']*p['temperature_ratio'],r1,r2]
    return np.r_[np.log(v)/SCALES,p['eccentricity']/.055]
def neighborhood(mode,p):
    return '/'.join(map(str,(mode,math.floor(math.log(p['period'])/.42),math.floor(math.log(p['mass_ratio'])/.30),math.floor(math.log(p['primary_teff'])/.19))))
def mode_for(region):
    if region in ('broad-contact','low-q-contact'):return 'contact'
    if 'semi' in region:return 'semi_'+region.split('-')[-1]
    return 'detached'
def width(region):return 2 if region in ('broad-hot','m31-overlap') else 3 if region=='eccentric-grazing' else 1
def strata():
    out={}
    for partition in ('sealed_test','development','train','diagnostic'):
        for region in (*TARGETED,*BROAD,'low-q-contact'):
            if region=='low-q-contact':
                if partition!='diagnostic':continue
                n=30;pilot=0;attempts=30
            elif region in BROAD:
                if partition not in ('development','train'):continue
                n=320 if partition=='train' else 80;pilot=0;attempts=3*n
            else:
                if partition=='diagnostic':continue
                n=240 if partition=='train' else 30
                pilot=60 if partition=='train' else 0
                attempts=3*n
            s=partition+'/'+region
            out[s]=dict(target=n,pilot=pilot,max_native_attempts=attempts,group_size=width(region),seed=seed('sobol',s),quota=partition!='diagnostic')
    return out

class Near:
    def __init__(self,points=()):
        self.values=list(points);self.buffer=[];self.tree=cKDTree(self.values) if self.values else None
    def distance(self,x):
        d=float(self.tree.query(x,p=np.inf)[0]) if self.tree is not None else math.inf
        if self.buffer:d=min(d,float(np.min(np.max(np.abs(np.asarray(self.buffer)-x),axis=1))))
        return d
    def add(self,x):
        self.buffer.append(x)
        if len(self.buffer)>=64:
            self.values.extend(self.buffer);self.buffer=[];self.tree=cKDTree(self.values)

class Rejected(Exception):
    def __init__(self,reason,detail):self.reason=reason;self.detail=detail
def bridge_coordinates(p):
    q=p['mass_ratio']
    return np.array([p['period'],p['primary_mass'],q,p['primary_teff'],p['primary_teff']*p['temperature_ratio'],
                     p['radius_primary']/lobe(q,0,1),p['radius_secondary']/lobe(q,0,2),p['hot_efficiency'],math.cos(math.radians(p['inclination']))])
M31=bridge_coordinates(ANCHORS['m31'])
OVERLAP=np.array([bridge_coordinates(ANCHORS['coverage'][k]) for k in ANCHORS['order']])
def proposal(region,u):
    mode=mode_for(region);hot=region in ('broad-hot','m31-overlap');graze=region=='eccentric-grazing'
    q=logu(.14,1.5,u[0]);m=logu(.42,11.9,u[1]);t=logu(3501,24950,u[2])
    if region=='broad-detached':t=logu(3501,44500,u[2])
    extended_ck=region=='broad-detached' and t>=25000
    t2=uni(max(3501,.40*t),min(29950,1.40*t),u[3])
    pbound={'detached':(.21,99.),'contact':(.20,65.),'semi_primary':(.24,35.),'semi_secondary':(.24,35.)}[mode]
    per=logu(*pbound,u[4]);cosi=float(u[5]);e=uni(.008,.48,u[6]) if mode=='detached' and u[7]>=.30 else 0.
    w=uni(0.,360.,u[8]) if e else (90. if mode=='detached' else 0.)
    fit1,fit2=uni(.075,.94,u[9]),uni(.075,.94,u[10])
    refl=bool(u[12]<.55);dist=True if mode!='detached' else bool(u[13]<.67)
    z=uni(-2.5,.5,u[16]);sync1=logu(.78,1.32,u[17]);sync2=logu(.78,1.32,u[18])
    g1=uni(.25,1,u[19]);g2=uni(.25,1,u[20]);a1=uni(.30,1,u[21]);a2=uni(.30,1,u[22])
    he=uni(-1.55,-.42,u[23]);ld=uni(.005,.15,u[24]);details={}
    if extended_ck:
        m=logu(1.3,11.9,u[1]);per=logu(.38,4.5,u[4]);e=0.;w=90.
        t2=uni(max(8000,.40*t),min(29000,1.10*t),u[3]);details['ck_temperature_bridge']=True
    if region=='broad-hot':
        m=logu(.30,.78,u[1]);q=logu(.17,1.15,u[0]);t=logu(40000.,140000.,u[2]);t2=uni(3501,8800,u[3])
        per=logu(.12,.65,u[4]);fit1=uni(.075,.92,u[9]);fit2=uni(.13,.96,u[10]);a2=uni(.35,1,u[22])
    if region=='m31-overlap':
        mix=float(u[0]);weights=-np.log(np.maximum(u[25:29],1e-14));weights/=weights.sum()
        center=(1-mix)*M31+mix*(weights@OVERLAP)
        c=center+(u[1:10]*2-1)*[.042,.12,.14,10000.,1650.,.16,.16,.20,.20]
        per,m,q,t,t2,fit1,fit2,a2,cosi=map(float,c)
        bounds=[(.12,.28),(.30,.78),(.17,.65),(44000,86000),(3500.,8800.),(.04,.99),(.08,.99),(.45,1.),(0.,math.cos(math.radians(44)))]
        if any(not lo<=v<=hi for v,(lo,hi) in zip(c,bounds)):raise Rejected('outside design envelope','M 3-1 corridor coordinate outside its documented bounds')
        e=0.;w=90.;dist=True;refl=True
        details=dict(path_fraction=mix,overlap_weights=weights.tolist())
    if graze:
        e=uni(.08,.58,u[6]);w=uni(0,360,u[8]);per=logu(.45,22,u[4]);m=logu(.50,6.,u[1])
        t=logu(3800.,19500.,u[2]);t2=uni(max(3501,.52*t),min(21500.,1.17*t),u[3])
        if abs(e*math.sin(math.radians(w)))<.105:raise Rejected('outside design envelope','two conjunctions too similar to isolate one disappearance')
    fill=None;free=None
    if mode=='contact':
        sync1=sync2=1.;fill=uni(.02,.67,u[9]);dist=True
        if region=='low-q-contact':q=logu(.12,.22599,u[0]);fill=uni(.02,.10,u[9]);per=logu(.22,11.,u[4])
        pot=roche.fillout_factor_to_pot(q,fill)
        r1,r2=[float(roche.pot_to_requiv_contact(pot,q,1.,star)) for star in (1,2)]
    else:
        if mode=='semi_primary':sync1=1.
        if mode=='semi_secondary':sync2=1.
        l1,l2=lobe(q,e,1,sync1),lobe(q,e,2,sync2)
        if mode.startswith('semi'):
            free=uni(.09,.994,u[9])
            r1,r2=(l1,l2*free) if mode=='semi_primary' else (l1*free,l2)
        elif graze:
            rs=uni(.09,.21,u[9]);r1=rs*uni(.22,.78,u[10]);r2=rs-r1
            details.update(limiting_event='secondary' if math.sin(math.radians(w))>0 else 'primary')
        elif extended_ck:r1,r2=uni(.08,.26,u[9]),l2*uni(.13,.71,u[10])
        else:r1,r2=l1*fit1,l2*fit2
        if mode=='detached' and (r1>=.985*l1 or r2>=.985*l2 or r1+r2>=1-e):
            raise Rejected('invalid geometry','periastron Roche overflow or intersecting equivalent spheres')
    sma=(2942.295189505944*m*(1+q)*per*per/(4*math.pi**2))**(1/3)
    logg=[4.438+math.log10(mm/(sma*rr)**2) for mm,rr in ((m,r1),(m*q,r2))]
    if hot and not 4.75<=logg[0]<=6.50:raise Rejected('atmosphere limits','primary mean logg outside the native TMAP sdO axis [4.75,6.50]')
    details['proposed_logg_cgs']=logg
    physics=dict(metallicity_dex=z,blackbody_linear_ld=ld if hot else None,
                 primary=dict(spin_ratio=sync1,gravity_darkening=g1,reflection_fraction=a1),
                 secondary=dict(spin_ratio=sync2,gravity_darkening=g2,reflection_fraction=a2))
    p=dict(period=per,epoch=0.,primary_mass=m,mass_ratio=q,primary_teff=t,temperature_ratio=t2/t,
           inclination=math.degrees(math.acos(cosi)),eccentricity=e,omega=w,radius_primary=r1,radius_secondary=r2,
           fillout_factor=fill if fill is not None else .25,contact=mode=='contact',semidetached=mode.startswith('semi'),
           donor='secondary' if mode=='semi_secondary' else 'primary',irradiation=refl,distortion=dist,native_physical_inputs=physics)
    if hot:p.update(hot_efficiency=a2,hot_loghefrac=he)
    return p,dict(mode=mode,regime='hot' if hot else 'ordinary',mesh=1000 if mode=='detached' else 1500,
        group_size=width(region),free_lobe_fraction=free,proposed_radii_over_a=[r1,r2],sampling_details=details)
def grazing_inclination(p,event,impact):
    e=p['eccentricity'];w=math.radians(p['omega']);r=p['radius_primary']+p['radius_secondary']
    center=math.pi/2 if event=='primary' else 1.5*math.pi
    def objective(c):
        def projected(lon):
            distance=(1-e*e)/(1+e*math.cos(lon-w))
            return distance*math.hypot(math.cos(lon),c*math.sin(lon))
        return minimize_scalar(projected,bounds=(center-.7,center+.7),method='bounded',options={'xatol':1e-12}).fun/r-impact
    return math.degrees(math.acos(brentq(objective,0.,.95,xtol=2e-13)))
def variants(p,g,region,u):
    variants=['blackbody','tmap_sdO'] if g['regime']=='hot' else ['outside','near','inside'] if region=='eccentric-grazing' else ['single']
    out=[]
    for v in variants:
        args=dict(p);impact=None
        if g['regime']=='hot':args['hot_atmosphere']=v
        if region=='eccentric-grazing':
            impact={'outside':uni(1.055,1.10,u[14]),'near':uni(.985,1.015,u[15]),'inside':uni(.82,.92,u[14])}[v]
            args['inclination']=grazing_inclination(p,g['sampling_details']['limiting_event'],impact)
        out.append(dict(variant=v,parameters=args,proposed_projected_separation_ratio=impact))
    return out
@contextmanager
def gztext(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=5) as gz,io.TextIOWrapper(gz,encoding='utf-8',newline='') as out:yield out
FIELDS='curve_id source_id group_id stratum partition region sequence sobol_index neighborhood_id nominal_or_reserve variant geometry donor atmosphere_primary atmosphere_secondary period_d M1_Msun q_M2_over_M1 inclination_deg cos_inclination eccentricity omega_deg T1_K T2_K T2_over_T1 R1_over_a R2_over_a fillout_factor free_lobe_fraction primary_spin_ratio secondary_spin_ratio primary_gravity_darkening secondary_gravity_darkening primary_reflection_fraction secondary_reflection_fraction metallicity_dex TMAP_log10_He_H blackbody_linear_LD irradiation_enabled distortion_roche limiting_event projected_separation_ratio bridge_path_fraction mesh_triangles'.split()
def flat(g,v,n):
    p=v['parameters'];a=p['native_physical_inputs'];d=g['sampling_details'];at=p.get('hot_atmosphere','ck2004')
    values=[sha(('native-batch-1.2.0/'+v['id']).encode()),v['id'],g['group_id'],g['stratum'],g['partition'],g['region'],g['sequence'],g['sobol_index'],g['neighborhood_id'],'nominal' if g['sequence']<n else 'reserve',v['variant'],
            'semi-detached' if g['mode'].startswith('semi') else g['mode'],p['donor'] if p['semidetached'] else None,at,'ck2004',p['period'],p['primary_mass'],p['mass_ratio'],p['inclination'],math.cos(math.radians(p['inclination'])),p['eccentricity'],p['omega'],p['primary_teff'],p['primary_teff']*p['temperature_ratio'],p['temperature_ratio'],p['radius_primary'],p['radius_secondary'],p['fillout_factor'] if p['contact'] else None,g['free_lobe_fraction'],a['primary']['spin_ratio'],a['secondary']['spin_ratio'],a['primary']['gravity_darkening'],a['secondary']['gravity_darkening'],a['primary']['reflection_fraction'],a['secondary']['reflection_fraction'],a['metallicity_dex'],p.get('hot_loghefrac') if at=='tmap_sdO' else None,a['blackbody_linear_ld'] if at=='blackbody' else None,p['irradiation'],p['distortion'] if g['mode']=='detached' else True,d.get('limiting_event'),v.get('proposed_projected_separation_ratio'),d.get('path_fraction'),g['mesh']]
    return dict(zip(FIELDS,values,strict=True))
def freeze():
    assert not (ROOT/'plan/freeze.json').exists(),'Frozen design already exists'
    strata_plan=strata(); archived=defaultdict(list);cell_roles={}; roles={}; counts=Counter()
    with gzip.open(BASE/'manifests/curves.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            mode='semi_'+r['donor'] if r['donor'] else r['geometry'];counts['archive_rows']+=1
            v=list(map(float,[r[k] for k in ('period_d','q_M2_over_M1','M1_Msun','T1_K','T2_K','R1_over_a','R2_over_a','eccentricity')]))
            archived[mode].append(np.r_[np.log(v[:7])/SCALES,v[7]/.055])
            if r['neighborhood_id']:
                assert cell_roles.setdefault(r['neighborhood_id'],r['partition'])==r['partition']
    archive={k:Near(v) for k,v in archived.items()};fresh=defaultdict(Near)
    def role(key):
        if key in cell_roles:return cell_roles[key]
        u=seed('partition',key)%100
        return 'diagnostic' if u<4 else 'sealed_test' if u<22 else 'development' if u<47 else 'train'
    def logreject(f,s,j,why,detail,u,cell):
        counts[why]+=1
        f.write(pack(dict(stratum=s,sobol_index=j,reason=why,detail=detail,neighborhood_id=cell,sobol_coordinates=u.tolist())).decode()+'\n')
    with gztext(ROOT/'plan/candidates.jsonl.gz') as groups,gztext(BATCH/'manifests/frozen-parameters.csv.gz') as tab,gztext(ROOT/'plan/rejected-draws.jsonl.gz') as rejects:
        writer=csv.DictWriter(tab,fieldnames=FIELDS);writer.writeheader()
        for s,spec in strata_plan.items():
            sp,reg=s.split('/');w=width(reg);goal=spec['max_native_attempts']//w
            stream=qmc.Sobol(d=30,scramble=True,seed=spec['seed']);good=j=0
            while good<goal and j<262144:
                for u in stream.random(1024):
                    if good>=goal:break
                    j+=1;key=None
                    try:
                        p,g=proposal(reg,u);key=neighborhood(g['mode'],p)
                        if role(key)!=sp:raise Rejected('neighborhood assignment',role(key))
                        x=metric(p,*g['proposed_radii_over_a']);mode=g['mode']
                        if archive[mode].distance(x)<=1:raise Rejected('v1.1.0 neighbor','within frozen eight-coordinate distance of an archived design')
                        if any(tree.distance(x)<=1 for (md,pp),tree in fresh.items() if md==mode and pp!=sp):raise Rejected('cross-split neighbor','new group in another partition')
                        if fresh[(mode,sp)].distance(x)<=.30:raise Rejected('related same-split parent','within 0.30 in the archive distance metric')
                        members=variants(p,g,reg,u)
                    except Rejected as ex:logreject(rejects,s,j-1,ex.reason,ex.detail,u,key);continue
                    except (ArithmeticError,ValueError,RuntimeError) as ex:logreject(rejects,s,j-1,'invalid geometry',str(ex)[:240],u,key);continue
                    gid=f'b12-{sp}-{reg}-{good:05d}';fresh[(mode,sp)].add(x)
                    assert roles.setdefault(key,sp)==sp
                    g.update(group_id=gid,candidate_id=gid,partition=sp,stratum=s,region=reg,sobol_index=j-1,sequence=good,neighborhood_id=key,members=members)
                    for member in members:
                        member['id']=gid+'-'+member['variant'];writer.writerow(flat(g,member,spec['target']//w))
                    groups.write(pack(g).decode()+'\n');good+=1
            spec.update(reserve_and_nominal_groups=good,draws_examined=j);print(s,good,goal,j,flush=True)
    lock=dict(version='1.2.0-batch',base_version='1.1.0',base_commit=BASE_COMMIT,seed=SEED,strata=strata_plan,
        archive_rows=counts.pop('archive_rows'),prior_occupied_cells=len(cell_roles),new_cells=roles,rejected_draws=dict(counts),
        samples=512,phase='-0.5 + k/512, k=0..511; t0_supconj',pilot='120 usable training targets, 60 M 3-1 and 60 eccentric grazing; other partitions held until gate',
        replacement='Strict ordered reserve within the same split and region, whole groups only. Every member consumes a native attempt. Diagnostics stop at 30 attempts.',
        neighborhood='Preserve every occupied v1.1.0 cell. Otherwise frozen hash of geometry, floor(ln P/.42), floor(ln q/.30), floor(ln T1/.19) assigns a partition.',
        leakage='Chebyshev distance using ln(P)/.18, ln(q)/.13, ln(M1)/.18, ln(T1)/.085, ln(T2)/.085, ln(R1/a)/.10, ln(R2/a)/.10, e/.055. Require >1 to all v1.1.0 and across new splits, >0.30 to a separate new same-split parent. Inclination and atmosphere excluded from distance.',
        screens='All discarded Sobol draws include their 30 coordinates, indexed seed and reason, including partition routing.',
        parity_tolerances=dict(max_absolute=1e-8,rms=1e-9),grazing_acceptance='All three native arrays, both eclipses inside, only the named limiting eclipse absent outside, native only-horizon depth >=0.0001 on two adjacent samples. Near point retained as measured.',
        candidate_file_sha256=filehash(ROOT/'plan/candidates.jsonl.gz'),manifest_sha256=filehash(BATCH/'manifests/frozen-parameters.csv.gz'),
        rejected_draws_sha256=filehash(ROOT/'plan/rejected-draws.jsonl.gz'),baseline_index_sha256=filehash(BASE/'manifests/curves.csv.gz'),
        design_code_sha256=filehash(Path(__file__)),bridge_anchor_sha256=filehash(ROOT/'plan/bridge-anchors.json'))
    write(ROOT/'plan/freeze.json',lock)
if __name__=='__main__':freeze()
