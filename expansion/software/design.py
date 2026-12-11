"""Freeze the joint Sobol designs, whole-neighborhood splits and ordered reserves."""
from common import *
set_env('ordinary')
import argparse,csv,math
from collections import Counter, defaultdict
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc
from phoebe.constraints import builtin as roche

MODES={'broad-detached':'detached','broad-contact':'contact','broad-semi-primary':'semi_primary','broad-semi-secondary':'semi_secondary',
       'broad-hot':'detached','grazing':'detached','shallow-contact':'contact','near-primary':'semi_primary','near-secondary':'semi_secondary'}
QUOTAS={'broad-detached':160,'broad-contact':160,'broad-semi-primary':160,'broad-semi-secondary':160,'broad-hot':160,
        'grazing':450,'shallow-contact':200,'near-primary':100,'near-secondary':100}
HOLD={'broad-detached':12,'broad-contact':9,'broad-semi-primary':8,'broad-semi-secondary':8,'broad-hot':16,
      'grazing':30,'shallow-contact':14,'near-primary':8,'near-secondary':8}
SIZE={'grazing':3,'broad-hot':2}
BASE=ROOT.parent/'base/v1.0.0'
def seed(*parts):
    return int(sha('/'.join(map(str,(SEED,*parts))).encode())[:8],16)
def mix(a,b,u):return float(a+(b-a)*u)
def logmix(a,b,u):return math.exp(mix(math.log(a),math.log(b),u))
def lobe(q,e,star):
    return float(roche.requiv_L1(q,1.,e,1.,0.,0.,0.,0.,star))
def metric(period,q,m,t1,t2,r1,r2,e):
    return [math.log(a)/b for a,b in zip([period,q,m,t1,t2,r1,r2],[.18,.13,.18,.085,.085,.10,.10])]+[e/.055]
def cell(mode,p):
    return '/'.join(map(str,[mode,math.floor(math.log(p['period'])/.42),math.floor(math.log(p['mass_ratio'])/.30),math.floor(math.log(p['primary_teff'])/.19)]))
def cell_split(key):
    bin_=seed('neighborhood',key)%100
    return 'sealed_test' if bin_<18 else 'development' if bin_<36 else 'train'
class Neighbors:
    def __init__(self,points=()):
        self.points=list(points);self.rebuild()
    def rebuild(self):
        self.tree=cKDTree(self.points) if self.points else None
        self.buffer=[]
    def near(self,vector):
        if self.tree is not None and self.tree.query(vector,p=np.inf)[0] <=1.:return True
        return bool(self.buffer and np.any(np.max(np.abs(np.array(self.buffer)-vector),axis=1)<=1))
    def add(self,v):
        self.buffer.append(v)
        if len(self.buffer)>=160:
            self.points.extend(self.buffer);self.rebuild()

def make(region,u):
    bridge=region.startswith('bridge');mode='detached' if bridge else MODES[region]
    hot=region=='broad-hot'
    q=logmix(.14,1.5,u[0]);m=logmix(.42,11.9,u[1]);t=logmix(3550,24950,u[2])
    t2=mix(max(3501.,.40*t),min(29950.,1.40*t),u[3])
    lim={'detached':(.21,99.),'contact':(.20,65.),'semi_primary':(.24,35.),'semi_secondary':(.24,35.)}[mode]
    period=logmix(*lim,u[4]);incl=math.degrees(math.acos(mix(.001,.89,u[5])))
    ecc=mix(.012,.48,u[6]) if mode=='detached' and u[7]<.32 else 0.
    omega=mix(0,360,u[8]) if ecc else 90.
    if region=='grazing':
        ecc=0.;omega=90.;m=logmix(.55,6.,u[1]);period=logmix(.38,19.,u[4]);t=logmix(3900,18900,u[2]);t2=mix(max(3550,.52*t),min(1.17*t,21200),u[3])
    if region=='shallow-contact':q=mix(.18,1.35,u[0]);incl=mix(43,89.9,u[5]);period=logmix(.22,11,u[4])
    if hot:
        q=logmix(.18,1.15,u[0]);m=logmix(.30,.75,u[1]);t=mix(44550,139000,u[2]);t2=mix(3550,8250,u[3]);period=logmix(.14,.65,u[4]);ecc=0.;omega=90.
    if bridge:
        bin_=int(region[-1]);lo=25000+4875*bin_
        t=mix(lo,lo+4875,u[2]);t2=mix(max(.40*t,8000),min(1.10*t,29000),u[3]);m=logmix(1.3,11.9,u[1]);period=logmix(.38,4.5,u[4]);ecc=0.;omega=90.
    l1,l2=lobe(q,ecc,1),lobe(q,ecc,2)
    fill=None;free=None
    if mode=='contact':
        fill=mix(.02,.10,u[9]) if region=='shallow-contact' else mix(.05,.67,u[9])
        pot=roche.fillout_factor_to_pot(q,fill);r1,r2=[float(roche.pot_to_requiv_contact(pot,q,1.,n)) for n in (1,2)]
    elif mode.startswith('semi'):
        free=mix(.855,.994,u[9]) if region.startswith('near-') else mix(.09,.925,u[9])
        r1=l1*(free if mode=='semi_secondary' else 1.);r2=l2*(free if mode=='semi_primary' else 1.)
    elif region=='grazing':
        total=mix(.09,.21,u[9]);r1=total*mix(.22,.77,u[10]);r2=total-r1
    elif hot:
        r1=l1*mix(.08,.79,u[9]);r2=l2*mix(.40,.96,u[10]);incl=math.degrees(math.acos(min(.64,(r1+r2)*mix(.12,1.16,u[5]))))
    elif bridge:
        r1=mix(.08,.26,u[9]);r2=l2*mix(.13,.71,u[10]);incl=mix(58,89.95,u[5])
    else:
        r1=l1*mix(.075,.93,u[9]);r2=l2*mix(.075,.93,u[10])
    if mode=='detached' and (r1>=.978*l1 or r2>=.978*l2):return None
    if mode=='detached' and not hot and not bridge and region!='grazing' and u[11]<.57:
        incl=math.degrees(math.acos(min(.97,(r1+r2)*mix(.02,1.10,u[5])/(1-ecc))))
    p=dict(period=float(period),epoch=0.,primary_mass=float(m),primary_teff=float(t),temperature_ratio=t2/t,mass_ratio=float(q),
           eccentricity=ecc,omega=omega,inclination=incl,radius_primary=float(r1),radius_secondary=float(r2),fillout_factor=fill if fill is not None else .25,
           contact=mode=='contact',semidetached=mode.startswith('semi'),donor='secondary' if mode=='semi_secondary' else 'primary',
           irradiation=True if hot else bool(u[12]<.48),distortion=True if hot else bool(u[13]<.62))
    if hot:
        p.update(hot_efficiency=mix(.35,1.,u[14]),hot_loghefrac=mix(-1.54,-.43,u[15]))
    if hot:
        a=(2942.295189505944*m*(1+q)*period*period/(4*math.pi**2))**(1/3)
        log_g1=4.438+math.log10(m/(a*r1)**2)
        if not 4.78<=log_g1<=6.44:return None
    portions=['tmap_sdO','blackbody'] if hot else ['outside','near','inside'] if region=='grazing' else ['single']
    members=[]
    for suffix in portions:
        v=dict(p);impact=None
        if hot:v['hot_atmosphere']=suffix
        if region=='grazing':
            impact={'outside':mix(1.025,1.075,u[14]),'near':mix(.995,1.005,u[15]),'inside':mix(.915,.965,u[14])}[suffix]
            v['inclination']=math.degrees(math.acos(impact*(r1+r2)))
        members.append(dict(variant=suffix,parameters=v,proposed_projected_separation_ratio=impact))
    return dict(mode=mode,regime='hot' if hot else 'ordinary',mesh=1000 if hot else 1000 if mode=='detached' else 1500,
                members=members,free_lobe_fraction=free,proposed_radii_over_a=[r1,r2],group_size=len(members)),metric(period,q,m,t,t2,r1,r2,ecc)

def freeze(absolute_bridge):
    indexed=defaultdict(list)
    with gzip.open(BASE/'manifests/curves.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            mode='semi_'+r['donor'] if r['donor'] else r['geometry']
            indexed[mode].append(metric(*[float(r[k]) for k in ('period_d','q_M2_over_M1','M1_Msun','T1_K','T2_K','R1_over_a','R2_over_a','eccentricity')]))
    archive={k:Neighbors(v) for k,v in indexed.items()};fresh={k:Neighbors() for k in archive}
    strata={};allgroups=[];exclusions=Counter()
    for split in ['train','development','sealed_test']:
        targets=dict(QUOTAS if split=='train' else HOLD)
        for b in range(4):targets['bridge-'+str(b)]=(19 if absolute_bridge else 25) if split=='train' else 3
        for region,target in targets.items():
            name=split+'/'+region
            small=SIZE.get(region,1)
            if split=='train':
                pilot=(2 if region.startswith('bridge') and int(region[-1])%2==0 else 3) if region.startswith('bridge') else int(target*.10)
            else:
                pilot=(1 if region=='bridge-'+('0' if split=='development' else '3') else 0) if region.startswith('bridge') else (small if region in ('broad-hot','grazing') else 1)
            assert target%small==0 and pilot%small==0
            count_raw=target*3
            # One ordered reserve group for every available native-attempt unit when a support-only proposal is skipped.
            count=count_raw//small * (4 if region.startswith('bridge') else 1)
            stream=qmc.Sobol(d=16,scramble=True,seed=seed('sobol',name))
            good=0;index=0
            while good<count:
                coords=stream.random(1)[0];index+=1
                candidate=make(region,coords)
                if candidate is None:exclusions[name+' geometry']+=1;continue
                g,x=candidate;key=cell(g['mode'],g['members'][0]['parameters'])
                if cell_split(key)!=split:continue
                if archive[g['mode']].near(x):exclusions[name+' near_archive']+=1;continue
                if fresh[g['mode']].near(x):exclusions[name+' near_new_group']+=1;continue
                fresh[g['mode']].add(x)
                gid=f'e11-{split}-{region}-{good:04d}'
                g.update(group_id=gid,candidate_id=gid,partition=split,stratum=name,region=region,sobol_index=index-1,sequence=good,neighborhood_id=key)
                for v in g['members']:
                    v['id']=gid+'-'+v['variant']
                allgroups.append(g);good+=1
            strata[name]=dict(target=target,pilot=pilot,max_native_attempts=count_raw,group_size=small,seed=seed('sobol',name),reserve_groups=count)
    assert sum(v['target'] for v in strata.values())==(1976 if absolute_bridge else 2000)
    raw=b''.join(pack(g)+b'\n' for g in allgroups)
    atomic(ROOT/'plan/candidates.jsonl.gz',gzip.compress(raw,compresslevel=4,mtime=0))
    lock=dict(base_commit=BASE_COMMIT,seed=SEED,grid='phase[k] = -0.5 + k/512, k = 0..511, PHOEBE t0_supconj',n_samples=512,
              strata=strata,near_archive_and_new_exclusions=dict(exclusions),archive_rows_checked=sum(map(len,indexed.values())),
              neighborhood='Geometry, floor(ln(period_d)/0.42), floor(ln(q)/0.30), floor(ln(T1_K)/0.19). SHA-256 with seed assigns the whole cell to a partition.',
              leakage_metric='Reject any archive or other new parent with max norm <=1 across ln(P)/.18, ln(q)/.13, ln(M1)/.18, ln(T1)/.085, ln(T2)/.085, ln(R1/a)/.10, ln(R2/a)/.10, e/.055. Ignore inclination, atmosphere, irradiation and spin in this screen.',
              replacement='Ordered Sobol reserve in the same stratum and split. A complete atmosphere pair or grazing triplet occupies one group slot. Retain incomplete successful siblings separately. Table-probe rejections consume no light-curve attempt. Each native member call consumes one attempt, success or refusal. Stop at three native calls per planned curve or exhausted supported reserve. No transfer between temperature bins or strata.',
              parity_tolerances={'max_absolute':1e-8,'rms':1e-9,'archived_shape_max':2e-8},
              pilot_gates='Matched PHOEBE, driver, both table families, half-open grid and host parity. All available strata represented, inspect non-sealed pilot spectra and verify provenance and checksums before production.',
              fft_orders=[16,32,48,63,96,128],eclipse_depth_threshold=0.0001,eclipse_minimum_consecutive_samples=2,
              bridge_accounting='absolute including holdouts' if absolute_bridge else '100 dedicated plus independent holdout slots',
              bridge_support='CK2004, both stars at design Teff, mean logg and solar abundance, both actual tables at mu=.2,.7,1; require finite positive native intensity without extrapolation. Native surface-element guard remains active.',
              candidate_file_sha256=filehash(ROOT/'plan/candidates.jsonl.gz'),candidates=len(allgroups),reference_sha256=filehash(ROOT/'plan/reference.json'))
    write(ROOT/'plan/freeze.json',lock)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--absolute-bridge',action='store_true');args=p.parse_args()
    if (ROOT/'plan/freeze.json').exists():raise SystemExit('A frozen plan already exists')
    freeze(args.absolute_bridge)
