"""Assemble the append-only corpus view from verified Cabbage checkpoint receipts."""
from common import *
set_env('ordinary')
import csv,copy,io,math,statistics,time
from collections import Counter,defaultdict
from contextlib import ExitStack
import numpy as np
from science import coefficients,morphology,ORDERS
from coordinate import WORK,JOURNAL,RECEIPTS,quantities,check

BUNDLE=ROOT.parent
BASE=BUNDLE/'base/v1.0.0'
def output(stack,path):
    path=BUNDLE/path;path.parent.mkdir(parents=True,exist_ok=True)
    if path.suffix=='.gz':
        raw=stack.enter_context(path.open('wb'));gz=stack.enter_context(gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0,compresslevel=5))
        return stack.enter_context(io.TextIOWrapper(gz,encoding='utf-8',newline=''))
    return stack.enter_context(path.open('w',newline='',encoding='utf8'))
def physical(row):
    p,d=row['inputs'],row['derived']
    return design_hash(p['geometry'],p['donor'],p['period_d'],p['inclination_deg'],p['eccentricity'],p['omega_deg'],p['mass_primary_Msun'],p['q_M2_over_M1'],p['primary']['teff_K'],p['secondary']['teff_K'],d['primary_requiv_over_a'],d['secondary_requiv_over_a'])
def design_hash(geom,donor,period,inc,e,w,m,q,t1,t2,r1,r2):
    return sha(pack([geom,donor or None]+[format(float(v),'.12g') for v in [period,inc,e,w%360 if e else 0,m,q,t1,t2,r1,r2]]))
def jline(f,obj):f.write(pack(obj).decode()+'\n')
def materialize_active_settings(row):
    settings = row['native_settings']
    def value(qualifier, component=None):
        matches = [entry['value'] for twig, entry in settings.items()
                   if twig.split('@')[0] == qualifier and (component is None or twig.split('@')[1] == component)]
        if len(matches) != 1:
            raise ValueError((row['source_id'], qualifier, component, len(matches)))
        return matches[0]

    for component in ('primary', 'secondary'):
        darkening = row['inputs'][component]['limb_darkening']
        source = value('ld_coeffs_source', component)
        darkening['passband_coefficient_source'] = source if darkening['mode'] == 'lookup' else None
        darkening['bolometric_coefficient_source'] = value('ld_coeffs_source_bol', component)
    row['observation']['horizon_method'] = value('horizon_method')

def row_index(row,relative,line,spectrum):
    p=row['inputs'];d=row['derived'];g=row['split'];q=p['radius_constraint'];geom=p['geometry']
    return dict(curve_id=row['curve_id'],partition=g['partition'],group_id=g['group_id'],original_split=g['original'],source=row['source'],source_id=row['source_id'],
        training_allowed=int(g['training_allowed']),replay_ready=1,fft_grid_ready=1,fft_ready=1,fft_training_ready=int(row['fft_training_ready']),
        cross_split_group=0,cross_role_group=0,cross_partition_lineage=0,geometry=geom,donor=p['donor'] or '',atmosphere_primary=p['primary']['atmosphere'],atmosphere_secondary=p['secondary']['atmosphere'],
        passband=row['observation']['passband'],period_d=p['period_d'],inclination_deg=p['inclination_deg'],eccentricity=p['eccentricity'],omega_deg=p['omega_deg'],
        M1_Msun=p['mass_primary_Msun'],q_M2_over_M1=p['q_M2_over_M1'],T1_K=p['primary']['teff_K'],T2_K=p['secondary']['teff_K'],
        R1_over_a=d['primary_requiv_over_a'],R2_over_a=d['secondary_requiv_over_a'],fillout_factor=q['fillout_factor'],free_lobe_fraction=q['free_lobe_fraction'],
        n_samples=512,n_distinct_phases=512,uniform=1,repeated_orbital_endpoint=0,shard=relative,line=line,fft_shard=spectrum,release='1.1.0',
        membership=row['corpus_membership'],region=row['region'],neighborhood_id=row['neighborhood_id'],physical_design_id=row['physical_design_id'])
def csvwrite(path,headers,rows):
    with ExitStack() as stack:
        w=csv.writer(output(stack,path));w.writerow(headers);w.writerows(rows)
def run():
    end=read(WORK/'finished.json');spec=read(ROOT/'plan/freeze.json');digest=filehash(ROOT/'plan/freeze.json')
    entries=sorted([read(f) for f in JOURNAL.glob('*/*.json')],key=lambda r:r['group_id'])
    with gzip.open(ROOT/'plan/candidates.jsonl.gz','rt') as f:groups={g['group_id']:g for line in f if (g:=json.loads(line))}
    parity=read(ROOT/'parity/summary.json')
    runtime={h:read(ROOT/'parity'/h/'runtime.json') for h in parity['passed']}
    registry={}
    original=read(BASE/'metadata/sources.json')
    for regime,src in [('ordinary','ordinary'),('hot','hot-wide')]:
        registry[regime]=dict(phoebe_version='2.5.4',physics_commit=COMMITS[regime],repository=original[src]['repository'],
            original_source=src,base_commit=BASE_COMMIT,driver_file='expansion/software/pinned/'+regime+'.py',driver_sha256=DRIVERS[regime],
            entry_point='_physical_flux(..., _retry_invalid=False)' if regime=='ordinary' else '_hot_primary_flux(...)',
            planck_patch='expansion/software/pinned/native_planck.py' if regime=='ordinary' else None,
            planck_patch_sha256=filehash(ROOT/'software/pinned/native_planck.py') if regime=='ordinary' else None,
            table_sha256=HASHES[regime],normalization='divide by median of all 512 unrounded native fluxes',phase='-0.5 + arange(512)/512 cycles; t0_supconj',
            native_guard='Unmodified native PHOEBE geometry checks and native atmosphere extrapolation_max_frac=0.25. No automatic mesh retry. Bridge table preflight additionally requires positive finite specific intensity without extrapolation.')
    write(ROOT/'metadata/sources.json',registry)
    with gzip.open(BASE/'manifests/curves.csv.gz','rt') as f:
        reader=csv.DictReader(f);base_cols=reader.fieldnames;old=list(reader)
    cols=[*base_cols,'release','membership','fft_shard','region','neighborhood_id','physical_design_id']
    cov=Counter();expcov=Counter();curve_counts=Counter();group_counts=defaultdict(Counter);stats=defaultdict(Counter)
    fft_ready_by_membership=defaultdict(Counter)
    byhost=defaultdict(list);why=Counter();basephy=set();newphy=set();sup_phy=set();ngroups={};grids=Counter();temperature=defaultdict(list)
    grazing=defaultdict(Counter);max_full_error=0.;refs=0;attempts=0;partial=0;nh=set();nsup=set();partial_groups=0;failed_groups=0
    sh_count=Counter();streams={}
    with ExitStack() as stack:
        index=csv.DictWriter(output(stack,'manifests/curves.csv.gz'),fieldnames=cols);index.writeheader()
        for r in old:
            r['shard']='base/v1.0.0/'+r['shard'];r.update(release='1.0.0',membership='base',fft_shard='',region='',neighborhood_id='')
            vals=[float(r[k]) if r[k] else (0. if k=='omega_deg' and float(r['eccentricity'])==0. else None) for k in ['period_d','inclination_deg','eccentricity','omega_deg','M1_Msun','q_M2_over_M1','T1_K','T2_K','R1_over_a','R2_over_a']]
            d=design_hash(r['geometry'],r['donor'],*vals);r['physical_design_id']=d;basephy.add(d);index.writerow(r)
            group_counts[(r['group_id'],r['partition'],'1.0.0')]['base']+=1
            cov[(r['geometry'],r['donor'],r['atmosphere_primary'],r['atmosphere_secondary'],r['passband'],r['partition'],'base')]+=1
            curve_counts[('base',r['partition'])]+=1
            fft_ready_by_membership['base'][r['partition']]+=int(r['fft_ready'])
        del old
        refusals={};grazout={};logfiles={}
        for sp in ('train','development','sealed_test'):
            refusals[sp]=output(stack,'expansion/refusals/'+sp+'/native.jsonl.gz')
            grazout[sp]=output(stack,'expansion/reports/grazing/'+sp+'.jsonl.gz')
            logfiles[sp]=output(stack,'expansion/manifests/attempts/'+sp+'.jsonl.gz')
        for e in entries:
            gid=e['group_id'];g=groups[gid];split=g['partition'];strat=g['stratum'];key=(gid,split,'1.1.0')
            path=RECEIPTS/split/(gid+'.json.gz')
            if filehash(path)!=e['receipt_sha256']:raise RuntimeError('Changed checkpoint '+gid)
            result=json.loads(gzip.decompress(path.read_bytes()))
            check(dict(group=g,stage=e['stage'],plan_hash=digest),result)
            assert result['host'] in parity['passed'];byhost[e['host']].append(e)
            ngroups[gid]=g['neighborhood_id'];rr=result['results'];some=any(r['ok'] for r in rr)
            if not e['complete']:
                partial_groups+=int(some);failed_groups+=int(not some)
            jline(logfiles[split],dict(**e,sequence=g['sequence'],sobol_index=g['sobol_index'],neighborhood_id=g['neighborhood_id'],
                job_sha256=result['job_sha256'],member_set_sha256=result['results_sha256']))
            for m in rr:
                attempts+=1;stats[strat]['attempts']+=1
                if not m['ok']:
                    refs+=1;stats[strat]['refusals']+=1;why[(strat,m['reason'])]+=1
                    jline(refusals[split],m);continue
                row=m['row'];keep=e['complete'];membership='quota' if keep else 'partial_group'
                materialize_active_settings(row)
                row['split']['training_allowed'] = bool(keep and split == 'train')
                row['fft_training_ready'] = bool(row['fft_ready'] and row['split']['training_allowed'])
                if keep:
                    stats[strat]['accepted']+=1;nh.add(gid)
                else:
                    partial+=1;stats[strat]['supplementary']+=1;nsup.add(gid)
                row.update(corpus_membership=membership,quota_included=keep,parent_design_id=gid,physical_design_id=physical(row),
                    native_attempt={k:m[k] for k in ['stage','seconds','started_unix','max_rss_MiB','job_sha256','plan_sha256']},
                    source_registry_ref='expansion/metadata/sources.json',runtime_environment_ref='expansion/parity/'+m['host']+'/runtime.json',
                    numerical_profile={k:runtime[m['host']]['environment'][k] for k in ['OPENBLAS_CORETYPE','NPY_DISABLE_CPU_FEATURES']})
                (newphy if keep else sup_phy).add(row['physical_design_id'])
                curve_counts[(membership,split)]+=1;group_counts[key][membership]+=1
                target,coef=coefficients(row);max_full_error=max(max_full_error,target['full_reconstruction_max_absolute'])
                streamkey=(membership,split);i=sh_count[streamkey];slot=i//250
                prefix='expansion' if keep else 'expansion/supplementary'
                rel=f'{prefix}/records/{split}/{slot+1:03d}.jsonl.gz';fs=f'{prefix}/fft/{split}/{slot+1:03d}.jsonl.gz'
                if i%250==0:
                    if streamkey in streams:
                        for oldstream in streams[streamkey]:oldstream.close()
                    streams[streamkey]=(output(stack,rel),output(stack,fs))
                curve_file,fft_file=streams[streamkey];jline(curve_file,row);jline(fft_file,target);sh_count[streamkey]+=1
                r=row_index(row,rel,i%250+1,fs);index.writerow(r)
                fft_ready_by_membership[membership][split]+=int(r['fft_ready'])
                dims=(r['geometry'],r['donor'],r['atmosphere_primary'],r['atmosphere_secondary'],r['passband'],split,membership)
                cov[dims]+=1;expcov[(g['region'],*dims)]+=1;temperature[(g['region'],split,membership)].append([r['T1_K'],r['T2_K']])
                grids[(r['n_samples'],r['n_distinct_phases'],split,membership)]+=1
                if g['region']=='grazing':
                    metrics=morphology(row,coef,False);jline(grazout[split],dict(**metrics,corpus_membership=membership,proposed_projected_separation_ratio=row['proposed_projected_separation_ratio']))
                    gc=grazing[(split,membership,row['variant'])];gc['curves']+=1
                    if metrics['native'] is None:gc['inconclusive']+=1
                    else:
                        a,b=(metrics['native'][k]['detected'] for k in ['primary','secondary'])
                        gc['primary_detected']+=a;gc['secondary_detected']+=b;gc['either_detected']+=bool(a or b)
    hdr=['geometry','donor','atmosphere_primary','atmosphere_secondary','passband','partition','membership']
    csvwrite('inventory/coverage.csv',hdr+['curves'],([*k,v] for k,v in sorted(cov.items())))
    csvwrite('expansion/reports/coverage.csv',['region',*hdr,'curves'],([*k,v] for k,v in sorted(expcov.items())))
    csvwrite('expansion/reports/temperature.csv',['region','partition','membership','T1_min_K','T1_max_K','T2_min_K','T2_max_K'],
             ([*k,min(a for a,b in v),max(a for a,b in v),min(b for a,b in v),max(b for a,b in v)] for k,v in sorted(temperature.items())))
    csvwrite('expansion/reports/refusals.csv',['stratum','reason','attempts'],([*k,v] for k,v in sorted(why.items())))
    csvwrite('expansion/reports/grazing-counts.csv',['partition','membership','variant','curves','either_detected','primary_detected','secondary_detected','inconclusive'],
        ([*k,*[v[t] for t in ('curves','either_detected','primary_detected','secondary_detected','inconclusive')]] for k,v in sorted(grazing.items())))
    csvwrite('manifests/groups.csv.gz',['group_id','partition','release','neighborhood_id','base_curves','quota_curves','supplementary_curves'],
        ([gid,sp,release,ngroups.get(gid,''),v['base'],v['quota'],v['partial_group']] for (gid,sp,release),v in sorted(group_counts.items())))
    statrows=[]
    for k,v in spec['strata'].items():
        a=stats[k];remainder=v['target']-a['accepted']
        assert a['accepted']==end['accepted'].get(k,0) and a['attempts']==end['attempts'].get(k,0) and 0<=a['attempts']<=v['max_native_attempts']
        reason='filled' if not remainder else 'native attempt ceiling' if a['attempts']==v['max_native_attempts'] else 'supported frozen reserve exhausted'
        statrows.append([k,v['target'],a['accepted'],remainder,a['attempts'],v['max_native_attempts'],a['refusals'],a['supplementary'],reason])
    csvwrite('expansion/reports/quotas.csv',['stratum','target','accepted','shortfall','native_attempts','attempt_ceiling','native_refusals','supplementary_successes','status'],statrows)
    cap=defaultdict(list)
    with (WORK/'capacity.jsonl').open() as f:
        for line in f:
            e=json.loads(line);cap[e['host']].append(e)
    atomic(ROOT/'reports/host-capacity.jsonl.gz',gzip.compress((WORK/'capacity.jsonl').read_bytes(),mtime=0))
    host_summary={}
    for h,es in byhost.items():
        attempted=[a for e in es for a in e['attempts']]
        accepted=sum(len(e['attempts']) for e in es if e['complete']);rss=[a['max_rss_MiB'] for a in attempted if a['max_rss_MiB'] is not None]
        first=min(e['leased'] for e in es);last=max(e['received'] for e in es);wall=last-first
        host_summary[h]=dict(native_attempts=len(attempted),native_successes=sum(a['ok'] for a in attempted),accepted_curves=accepted,
            refusals=sum(not a['ok'] for a in attempted),first_lease_unix=first,last_receipt_unix=last,wall_minutes=wall/60,accepted_per_minute=60*accepted/wall,
            worker_wall_seconds_sum=sum(a['seconds'] for a in attempted),per_attempt_seconds=quantities([a['seconds'] for a in attempted]),
            maximum_worker_RSS_MiB=max(rss),minimum_observed_free_memory_GiB=min(x['memory_available_GiB'] for x in cap[h]),
            max_simultaneous_groups=max(x['active'] for x in cap[h]),max_capacity=max(x['capacity'] for x in cap[h]),minimum_capacity=min(x['capacity'] for x in cap[h]))
    write(ROOT/'reports/hosts.json',host_summary)
    summary=dict(version='1.1.0',base_commit=BASE_COMMIT,base_curves=sum(v for (k,s),v in curve_counts.items() if k=='base'),
        quota_target=2000,quota_successes=sum(end['accepted'].values()),unique_successful_native_calls=attempts-refs,
        native_attempts=attempts,native_refusals=refs,supplementary_successes=partial,
        quota_parent_designs=len(nh),quota_physical_designs_with_inclination=len(newphy),quota_neighborhoods=len({ngroups[k] for k in nh}),
        additional_partial_groups=partial_groups,all_failed_groups=failed_groups,
        distinct_physical_designs_all_new=len(newphy|sup_phy),distinct_physical_designs_base=len(basephy),distinct_physical_designs_primary_corpus=len(basephy|newphy),
        corpus_primary_curves=sum(v for (k,s),v in curve_counts.items() if k!='partial_group'),
        corpus_all_native_curves=sum(curve_counts.values()),protected_primary_groups=sum(v['base']+v['quota']>0 for v in group_counts.values()),
        counts_by_membership={k:{s:v for (m,s),v in curve_counts.items() if m==k} for k in ['base','quota','partial_group']},
        replay_and_fft_ready_by_membership=fft_ready_by_membership,
        full_fft_max_absolute_error=max_full_error,shortfalls={a[0]:a[3] for a in statrows if a[3]},fft_orders_pilot=ORDERS)
    assert summary['quota_successes']+partial+refs==attempts
    write(BUNDLE/'inventory/summary.json',summary)
    write(BUNDLE/'manifests/splits.json',dict(version='1.1.0',immutable_base_sealed_targets=9438,counts_by_membership=summary['counts_by_membership'],
        base_manifest='base/v1.0.0/manifests/split-policy.json',new_split_lock='expansion/plan/freeze.json',new_profiles='expansion/plan/somerville-profile-pilot.json',
        sealed_outputs=['base/v1.0.0/records/sealed_test','expansion/records/sealed_test','expansion/fft/sealed_test','expansion/supplementary/records/sealed_test','expansion/supplementary/fft/sealed_test']))
if __name__=='__main__':run()
