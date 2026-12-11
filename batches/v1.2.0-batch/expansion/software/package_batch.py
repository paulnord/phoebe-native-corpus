"""Build the batch from verified checkpoints, keeping parameter tables independent of flux."""
from common import *
set_env('ordinary')
import csv,io,math,re
from collections import Counter,defaultdict
from contextlib import ExitStack
import numpy as np
from design import FIELDS,flat,BATCH
from coordinate import WORK,RECEIPTS,JOURNAL,check,quantities
from science import coefficients

SPLITS=('train','development','sealed_test','diagnostic')
ADDED=['membership','quota_included','training_allowed','stage','host','native_seconds','max_rss_MiB','physical_design_id',
 'semi_major_axis_Rsun','M2_Msun','R1_Rsun','R2_Rsun','logg1_cgs','logg2_cgs','primary_lobe_fraction','secondary_lobe_fraction',
 'LD_mode_primary','LD_mode_secondary','LD_law_primary','LD_law_secondary','metallicity_primary_dex','metallicity_secondary_dex',
 'envelope_metallicity_dex','passband','n_phases','phase_zero','exposure_s','native_generator_commit','phoebe_version','raw_flux_sha256',
 'relative_flux_sha256','phase_sha256','record_shard','record_line','fft_shard','full_input_manifest']
def emit(f,v):f.write(pack(v).decode()+'\n')
def output(stack,root,rel):
    file=root/rel;file.parent.mkdir(parents=True,exist_ok=True)
    if file.suffix!='.gz':return stack.enter_context(file.open('w',newline='',encoding='utf8'))
    raw=stack.enter_context(file.open('wb'))
    zipped=stack.enter_context(gzip.GzipFile(filename='',fileobj=raw,mode='wb',compresslevel=5,mtime=0))
    return stack.enter_context(io.TextIOWrapper(zipped,encoding='utf8',newline=''))
def result_entries():
    with gzip.open(ROOT/'plan/candidates.jsonl.gz','rt') as f:g={q['group_id']:q for l in f if (q:=json.loads(l))}
    return g,sorted([read(p) for p in JOURNAL.glob('*/*.json')],key=lambda e:e['group_id'])
def physical(r):
    i=r['inputs'];d=r['derived']
    return sha(pack([i['geometry'],i['donor']]+[format(float(x),'.12g') for x in
        (i['period_d'],i['inclination_deg'],i['eccentricity'],i['omega_deg'] if i['eccentricity'] else 0,i['mass_primary_Msun'],
         i['q_M2_over_M1'],i['primary']['teff_K'],i['secondary']['teff_K'],d['primary_requiv_over_a'],d['secondary_requiv_over_a'])]))
def category(m):
    reason=m['reason']
    if reason=='atmosphere coverage':return 'atmosphere limits'
    if reason=='Roche geometry':return 'invalid geometry'
    if reason=='surface mesh':return 'mesh failure'
    if reason=='infrastructure error':return 'infrastructure error'
    return reason
def membership(group,receipt):
    if receipt['complete']:return 'diagnostic' if group['partition']=='diagnostic' else 'quota'
    if not any(m['ok'] for m in receipt['results']):return 'all_refused'
    return 'quality_rejected' if receipt['native_complete'] else 'partial_group'
def summarize_row(group,variant,spec,attempt,receipt):
    r=attempt['row'];inputs=r['inputs'];derived=r['derived'];obs=r['observation']
    row=flat(group,variant,spec['target']//group['group_size'])
    a,b=inputs['primary'],inputs['secondary']
    ms=inputs['mass_primary_Msun'];r1=derived['primary_requiv_Rsun'];r2=derived['secondary_requiv_Rsun']
    # Use the same PHOEBE critical-radius constraint for the reported lobe fractions.
    from design import lobe
    l1=lobe(inputs['q_M2_over_M1'],inputs['eccentricity'],1,a['spin_orbit_frequency_ratio'])
    l2=lobe(inputs['q_M2_over_M1'],inputs['eccentricity'],2,b['spin_orbit_frequency_ratio'])
    mem=membership(group,receipt);train=mem=='quota' and group['partition']=='train'
    v=dict(membership=mem,quota_included=mem=='quota',training_allowed=train,stage=attempt['stage'],host=attempt['host'],
           native_seconds=attempt['seconds'],max_rss_MiB=attempt['max_rss_MiB'],physical_design_id=physical(r),
           semi_major_axis_Rsun=derived['semi_major_axis_Rsun'],M2_Msun=derived['mass_secondary_Msun'],R1_Rsun=r1,R2_Rsun=r2,
           logg1_cgs=math.log10(27420.011165737316*ms/r1**2),logg2_cgs=math.log10(27420.011165737316*derived['mass_secondary_Msun']/r2**2),
           primary_lobe_fraction=derived['primary_requiv_over_a']/l1,secondary_lobe_fraction=derived['secondary_requiv_over_a']/l2,
           LD_mode_primary=a['limb_darkening']['mode'],LD_mode_secondary=b['limb_darkening']['mode'],
           LD_law_primary=a['limb_darkening']['law'],LD_law_secondary=b['limb_darkening']['law'],
           metallicity_primary_dex=a['abundance_dex'],metallicity_secondary_dex=b['abundance_dex'],
           envelope_metallicity_dex=inputs['envelope_abundance_dex'],passband=obs['passband'],n_phases=len(r['phase']),phase_zero=obs['phase_zero'],
           exposure_s=obs['exposure_s'],native_generator_commit=r['physics_commit'],phoebe_version=r['phoebe_version'],
           raw_flux_sha256=r['native_flux_sha256'],relative_flux_sha256=r['flux_sha256'],phase_sha256=r['phase_sha256'])
    row.update(v)
    row.update(period_d=inputs['period_d'],M1_Msun=ms,q_M2_over_M1=inputs['q_M2_over_M1'],inclination_deg=inputs['inclination_deg'],
               cos_inclination=math.cos(math.radians(inputs['inclination_deg'])),eccentricity=inputs['eccentricity'],omega_deg=inputs['omega_deg'],
               T1_K=a['teff_K'],T2_K=b['teff_K'],R1_over_a=derived['primary_requiv_over_a'],R2_over_a=derived['secondary_requiv_over_a'],
               T2_over_T1=b['teff_K']/a['teff_K'],fillout_factor=inputs['radius_constraint']['fillout_factor'],free_lobe_fraction=inputs['radius_constraint']['free_lobe_fraction'],
               primary_spin_ratio=a['spin_orbit_frequency_ratio'],secondary_spin_ratio=b['spin_orbit_frequency_ratio'],primary_gravity_darkening=a['gravity_darkening_bol'],
               secondary_gravity_darkening=b['gravity_darkening_bol'],primary_reflection_fraction=a['irradiation_reflection_fraction_bol'],secondary_reflection_fraction=b['irradiation_reflection_fraction_bol'],
               TMAP_log10_He_H=a['log10_He_H_by_number'],blackbody_linear_LD=a['limb_darkening']['coefficients'][0] if a['atmosphere']=='blackbody' else None)
    return row
def pilot_parameters():
    groups,entries=result_entries();lock=read(ROOT/'plan/freeze.json');rows=[]
    for e in entries:
        if e['stage']!='pilot' or not e['complete']:continue
        g=groups[e['group_id']];f=RECEIPTS/g['partition']/(g['group_id']+'.json.gz')
        if filehash(f)!=e['receipt_sha256']:raise RuntimeError(f)
        rec=json.load(gzip.open(f,'rt'))
        for v,m in zip(g['members'],rec['results'],strict=True):
            rows.append(summarize_row(g,v,lock['strata'][g['stratum']],m,rec))
    with ExitStack() as stack:
        w=csv.DictWriter(output(stack,BATCH,'manifests/pilot-parameters.csv.gz'),fieldnames=FIELDS+ADDED[:-4]);w.writeheader();w.writerows(rows)
    return len(rows)
def run():
    end=read(WORK/'finished.json');lock=read(ROOT/'plan/freeze.json');planhash=filehash(ROOT/'plan/freeze.json')
    groups,entries=result_entries();eligible=read(ROOT/'parity/summary.json')['passed']
    stage=WORK/'package-stage';stage.mkdir(exist_ok=True)
    n=Counter();attempts=Counter();reasons=Counter();limits=Counter();quality=Counter();perhost=defaultdict(list)
    coverage=defaultdict(list);sets=defaultdict(set);physical_ids=defaultdict(set);cells=defaultdict(set);nrows=Counter();group_dispositions=Counter()
    worst_fft=0.;max_shard=200
    with ExitStack() as stack:
        out=lambda rel:output(stack,stage,rel)
        params=csv.DictWriter(out('manifests/parameters.csv.gz'),fieldnames=FIELDS+ADDED);params.writeheader()
        refused_params=csv.DictWriter(out('manifests/refused-parameters.csv.gz'),fieldnames=FIELDS+['category','host','stage','error'])
        refused_params.writeheader()
        protected=csv.writer(out('manifests/groups.csv.gz'))
        protected.writerow(['group_id','neighborhood_id','partition','region','stage','host','members','native_successes','usable_group','membership','reason','receipt_sha256'])
        logs={sp:out(f'manifests/attempts/{sp}.jsonl.gz') for sp in SPLITS}
        errors={sp:out(f'refusals/native/{sp}.jsonl.gz') for sp in SPLITS}
        vecs={sp:out(f'manifests/physical-inputs/{sp}.jsonl.gz') for sp in SPLITS}
        qa={sp:out(f'reports/group-quality/{sp}.jsonl.gz') for sp in SPLITS}
        operational=out('refusals/infrastructure.jsonl.gz')
        issues=WORK/'infrastructure.jsonl'
        if issues.exists():
            for l in issues.read_text().splitlines():emit(operational,json.loads(l))
        streams={}
        for e in entries:
            gid=e['group_id'];g=groups[gid];sp=g['partition'];s=g['stratum'];spec=lock['strata'][s]
            f=RECEIPTS/sp/(gid+'.json.gz');assert filehash(f)==e['receipt_sha256']
            rec=json.load(gzip.open(f,'rt'));check(dict(group=g,stage=e['stage'],plan_hash=planhash),rec)
            assert e['host'] in eligible and e['host']==rec['host']
            mem=membership(g,rec);attempts[s]+=len(rec['results']);perhost[e['host']].append(e)
            group_dispositions[mem]+=1
            why=rec['quality']['reason'];quality[(s,why)]+=1
            protected.writerow([gid,g['neighborhood_id'],sp,g['region'],e['stage'],e['host'],g['group_size'],sum(m['ok'] for m in rec['results']),rec['complete'],mem,why,e['receipt_sha256']])
            emit(logs[sp],dict(**e,member_set_sha256=rec['results_sha256'],job_sha256=rec['job_sha256'],sobol_index=g['sobol_index'],neighborhood_id=g['neighborhood_id']))
            emit(qa[sp],dict(group_id=gid,partition=sp,region=g['region'],membership=mem,**rec['quality']))
            for variant,m in zip(g['members'],rec['results'],strict=True):
                if not m['ok']:
                    cat=category(m);reasons[(s,cat)]+=1
                    if cat=='atmosphere limits':
                        star=re.search(r"component=['\"](primary|secondary)['\"]",m.get('cause') or m['error'])
                        limits[(s,variant['parameters'].get('hot_atmosphere','ck2004'),star[1] if star else 'unspecified')]+=1
                    refused_params.writerow(dict(**flat(g,variant,spec['target']//g['group_size']),category=cat,host=m['host'],stage=m['stage'],error=m['error']))
                    emit(operational if cat=='infrastructure error' else errors[sp],dict(**m,category=cat))
                    continue
                row=m['row'];index=summarize_row(g,variant,spec,m,rec);uid=row['curve_id'];pid=index['physical_design_id']
                n[(s,mem)]+=1;physical_ids[mem].add(pid);sets[mem].add(gid);cells[mem].add(g['neighborhood_id'])
                row['split']['training_allowed']=index['training_allowed'];row['fft_training_ready']=index['training_allowed']
                row.update(corpus_membership=mem,quota_included=mem=='quota',parent_design_id=gid,physical_design_id=pid,
                           native_attempt={k:m[k] for k in ['stage','seconds','started_unix','max_rss_MiB','job_sha256','plan_sha256']},
                           source_registry_ref='expansion/metadata/sources.json',runtime_environment_ref=f'expansion/parity/{m["host"]}/runtime.json',group_quality_ref=f'reports/group-quality/{sp}.jsonl.gz')
                prefix='supplementary/' if mem in ('partial_group','quality_rejected') else ''
                key=(prefix,sp);i=nrows[key];no=i//max_shard+1
                shard=f'{prefix}records/{sp}/{no:03d}.jsonl.gz';fft=f'{prefix}fft/{sp}/{no:03d}.jsonl.gz'
                if i%max_shard==0:
                    if key in streams:
                        for stream in streams[key]:stream.close()
                    streams[key]=out(shard),out(fft)
                spec_fft,_=coefficients(row);worst_fft=max(worst_fft,spec_fft['full_reconstruction_max_absolute'])
                emit(streams[key][0],row);emit(streams[key][1],spec_fft)
                index.update(record_shard=shard,record_line=i%max_shard+1,fft_shard=fft,full_input_manifest=f'manifests/physical-inputs/{sp}.jsonl.gz')
                params.writerow(index);nrows[key]+=1
                emit(vecs[sp],{k:row[k] for k in ('curve_id','source_id','region','variant','parent_design_id','physical_design_id','neighborhood_id','split',
                     'corpus_membership','inputs','derived','observation','driver_parameters','native_settings','metadata_ref','factory_settings_ref','runtime_environment_ref','phase_grid','table_sha256')})
                cov_key=(g['region'],index['geometry'],index['donor'] or '',index['atmosphere_primary'],index['atmosphere_secondary'],index['passband'],sp,mem)
                coverage[cov_key].append(index)
        covhead=['region','geometry','donor','atmosphere_primary','atmosphere_secondary','passband','partition','membership']
        cv=csv.writer(out('reports/coverage.csv'));cv.writerow(covhead+['curves','physical_configurations','parent_groups'])
        extrema=csv.writer(out('reports/parameter-extrema.csv'));extrema.writerow(covhead+['parameter','applicable_curves','minimum','maximum'])
        nums=['period_d','M1_Msun','q_M2_over_M1','inclination_deg','cos_inclination','eccentricity','omega_deg','T1_K','T2_K','T2_over_T1','R1_over_a','R2_over_a','fillout_factor','free_lobe_fraction',
              'primary_spin_ratio','secondary_spin_ratio','primary_gravity_darkening','secondary_gravity_darkening','primary_reflection_fraction','secondary_reflection_fraction','metallicity_dex','TMAP_log10_He_H',
              'blackbody_linear_LD','projected_separation_ratio','bridge_path_fraction','semi_major_axis_Rsun','M2_Msun','R1_Rsun','R2_Rsun','logg1_cgs','logg2_cgs','primary_lobe_fraction','secondary_lobe_fraction']
        for k,rs in sorted(coverage.items()):
            cv.writerow([*k,len(rs),len({r['physical_design_id'] for r in rs}),len({r['group_id'] for r in rs})])
            for field in nums:
                v=[r[field] for r in rs if r[field] is not None]
                if v:extrema.writerow([*k,field,len(v),min(v),max(v)])
        quota=csv.writer(out('reports/quotas.csv'));quota.writerow(['stratum','planned','usable','shortfall','native_attempts','attempt_cap','native_or_infra_errors','supplementary_successes','diagnostic'])
        shortfalls={}
        for s,spec in lock['strata'].items():
            target=spec['target'];kept=n[(s,'quota' if spec['quota'] else 'diagnostic')]
            assert kept==end['accepted'].get(s,0) and attempts[s]==end['attempts'].get(s,0) and attempts[s]<=spec['max_native_attempts']
            if target>kept and spec['quota']:shortfalls[s]=target-kept
            quota.writerow([s,target,kept,target-kept if spec['quota'] else '',attempts[s],spec['max_native_attempts'],sum(k for (ss,why),k in reasons.items() if ss==s),n[(s,'partial_group')]+n[(s,'quality_rejected')],not spec['quota']])
        er=csv.writer(out('reports/refusals.csv'));er.writerow(['stratum','category','attempts']);er.writerows([s,why,v] for (s,why),v in sorted(reasons.items()))
        al=csv.writer(out('reports/atmosphere-limit-components.csv'));al.writerow(['stratum','primary_atmosphere_selector','component_named_by_native_error','refused_attempts'])
        al.writerows([*key,count] for key,count in sorted(limits.items()))
        qr=csv.writer(out('reports/group-outcomes.csv'));qr.writerow(['stratum','group_outcome','groups']);qr.writerows([s,why,v] for (s,why),v in sorted(quality.items()))
    capacity=defaultdict(list)
    for l in (WORK/'capacity.jsonl').read_text().splitlines():
        v=json.loads(l);capacity[v['host']].append(v)
    atomic(stage/'reports/host-capacity.jsonl.gz',gzip.compress((WORK/'capacity.jsonl').read_bytes(),mtime=0))
    hosts={}
    for h,es in perhost.items():
        ms=[m for e in es for m in e['attempts']];first=min(e['leased'] for e in es);last=max(e['received'] for e in es)
        kept=sum(len(e['attempts']) for e in es if e['complete'] and e['partition']!='diagnostic');cap=capacity[h]
        hosts[h]=dict(quota_curves=kept,native_attempts=len(ms),native_successes=sum(m['ok'] for m in ms),native_or_infra_failures=sum(not m['ok'] for m in ms),
                      first_lease_unix=first,last_receipt_unix=last,wall_minutes=(last-first)/60,quota_per_wall_minute=kept*60/(last-first),seconds_per_attempt=quantities([m['seconds'] for m in ms]),
                      maximum_worker_RSS_MiB=max(m['max_rss_MiB'] or 0 for m in ms),maximum_active_groups=max(v['active'] for v in cap),capacity_range=[min(v['capacity'] for v in cap),max(v['capacity'] for v in cap)])
    write(stage/'reports/hosts.json',hosts)
    memcounts=Counter();splitcounts=Counter();regcounts=Counter()
    for (s,mem),v in n.items():
        memcounts[mem]+=v
        if mem=='quota':split,reg=s.split('/');splitcounts[split]+=v;regcounts[reg]+=v
    summary=dict(version='1.2.0-batch',base_commit=BASE_COMMIT,quota_target=2600,quota_successes=memcounts['quota'],quota_split=splitcounts,quota_region=regcounts,
        native_attempts=sum(attempts.values()),all_successful_native_curves=sum(memcounts.values()),native_or_infra_errors=sum(reasons.values()),
        native_failures_by_category={k:sum(v for (s,why),v in reasons.items() if why==k) for k in sorted({'invalid geometry','atmosphere limits','mesh failure','infrastructure error'}|{k for s,k in reasons})},successes_by_membership=memcounts,
        physical_configurations={k:len(v) for k,v in physical_ids.items()},parent_groups={k:len(v) for k,v in sets.items()},neighborhoods={k:len(v) for k,v in cells.items()},
        attempted_group_dispositions=group_dispositions,
        rejected_proposal_draws=lock['rejected_draws'],shortfalls=shortfalls,diagnostic_attempts=attempts['diagnostic/low-q-contact'],grid_samples=512,max_full_fft_reconstruction_error=worst_fft,
        generation_wall_minutes=(max(v['last_receipt_unix'] for v in hosts.values())-min(v['first_lease_unix'] for v in hosts.values()))/60)
    assert summary['all_successful_native_curves']+summary['native_or_infra_errors']==summary['native_attempts']
    write(stage/'reports/summary.json',summary)
    write(stage/'manifests/splits.json',dict(base='v1.1.0',base_commit=BASE_COMMIT,immutable_plan_sha256=planhash,
        units='whole native curves; all inclinations and atmospheres of a physical parent stay together',
        planned=dict(train=2080,development=460,sealed_test=60),realized=splitcounts,diagnostics_outside_quota=True,
        grouped_manifest='manifests/groups.csv.gz',refusals='manifests/refused-parameters.csv.gz',
        separate_sealed_paths=['records/sealed_test','fft/sealed_test','supplementary/records/sealed_test','supplementary/fft/sealed_test','reports/group-quality/sealed_test.jsonl.gz']))
    for f in sorted(stage.rglob('*')):
        if f.is_file():
            dest=BATCH/f.relative_to(stage);dest.parent.mkdir(parents=True,exist_ok=True);os.replace(f,dest)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    import sys
    if '--pilot' in sys.argv:print(pilot_parameters())
    else:run()
