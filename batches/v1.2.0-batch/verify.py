"""Verify the native batch and its protected groups against the pinned v1.1.0 release."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_bytes())
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def jsonlines(path):
    with gzip.open(path,'rt') as f:
        for line in f:yield json.loads(line)
def table(path):
    with gzip.open(path,'rt') as f:yield from csv.DictReader(f)
def checksums(directory):
    names=set()
    for line in (directory/'SHA256SUMS').read_text().splitlines():
        wanted,name=line.split('  ',1)
        assert name not in names and digest(directory/name)==wanted,name
        names.add(name)
    return len(names)
def feature(values):
    return np.r_[np.log(values[:7])/[.18,.13,.18,.085,.085,.10,.10],values[7]/.055]
def features(row):
    return feature([float(row[k]) for k in ('period_d','q_M2_over_M1','M1_Msun','T1_K','T2_K','R1_over_a','R2_over_a','eccentricity')])
def arrayhash(v,dtype='<f8'):
    return hashlib.sha256(np.asarray(v,dtype=dtype).tobytes()).hexdigest()
def near(a,b):
    return math.isclose(float(a),float(b),rel_tol=5e-9,abs_tol=2e-10)
def verify(base,schema=True,all_files=True):
    from jsonschema import Draft202012Validator
    checksum_count=checksums(ROOT) if all_files else None
    oldsum=checksums(base); exp=ROOT/'expansion'; freeze=read(exp/'plan/freeze.json');summary=read(ROOT/'reports/summary.json')
    assert freeze['base_commit']==summary['base_commit']=='3165c1cd083bd50be4d1b68e70fbb62d4e73fb3b'
    assert digest(base/'manifests/curves.csv.gz')==freeze['baseline_index_sha256']
    assert digest(exp/'software/design.py')==freeze['design_code_sha256']
    for p,k in [(exp/'plan/candidates.jsonl.gz','candidate_file_sha256'),(exp/'plan/rejected-draws.jsonl.gz','rejected_draws_sha256'),(ROOT/'manifests/frozen-parameters.csv.gz','manifest_sha256')]:
        assert digest(p)==freeze[k]
    baseline={};arch=defaultdict(list);basecells={};old_groups=set()
    for r in table(base/'manifests/curves.csv.gz'):
        uid=r['curve_id'];assert uid not in baseline;baseline[uid]=r['partition'];old_groups.add(r['group_id'])
        mode='semi_'+r['donor'] if r['donor'] else r['geometry'];arch[mode].append(features(r))
        if r['neighborhood_id']:assert basecells.setdefault(r['neighborhood_id'],r['partition'])==r['partition']
    assert len(baseline)==freeze['archive_rows']==52660
    trees={k:cKDTree(v) for k,v in arch.items()}
    parent={};ids={};cells={};indices=defaultdict(set);by_mode=defaultdict(lambda:defaultdict(list));draw_class=Counter()
    for g in jsonlines(exp/'plan/candidates.jsonl.gz'):
        gid=g['group_id'];sp=g['partition'];mode=g['mode'];s=g['stratum'];key=g['neighborhood_id'];j=g['sobol_index']
        assert gid not in parent and gid not in old_groups and j not in indices[s]
        parent[gid]=g;indices[s].add(j);assert cells.setdefault(key,sp)==sp and basecells.get(key,sp)==sp
        p=g['members'][0]['parameters'];r1,r2=g['proposed_radii_over_a']
        by_mode[mode][sp].append(feature([p['period'],p['mass_ratio'],p['primary_mass'],p['primary_teff'],p['primary_teff']*p['temperature_ratio'],r1,r2,p['eccentricity']]))
        assert len(g['members'])==freeze['strata'][s]['group_size']
        omit={'hot_atmosphere'} if g['regime']=='hot' else {'inclination'} if g['region']=='eccentric-grazing' else set()
        match=lambda args:{k:v for k,v in args.items() if k not in omit}
        for v in g['members']:
            assert v['id'] not in ids and match(v['parameters'])==match(p)
            ids[v['id']]=(g,v)
        if g['regime']=='hot':assert {v['variant'] for v in g['members']}=={'blackbody','tmap_sdO'}
        if g['region']=='eccentric-grazing':
            assert [v['variant'] for v in g['members']]==['outside','near','inside']
            inc=[v['parameters']['inclination'] for v in g['members']];assert inc[0]<inc[1]<inc[2]
    for r in jsonlines(exp/'plan/rejected-draws.jsonl.gz'):
        s=r['stratum'];j=r['sobol_index'];assert j not in indices[s] and len(r['sobol_coordinates'])==30
        assert all(0<=v<1 for v in r['sobol_coordinates']);indices[s].add(j);draw_class[r['reason']]+=1
    assert dict(draw_class)==freeze['rejected_draws']
    for s,spec in freeze['strata'].items():assert indices[s]==set(range(spec['draws_examined'])),s
    mina=minb=float('inf')
    for mode,d in by_mode.items():
        for sp,vs in d.items():
            mina=min(mina,float(np.min(trees[mode].query(vs,p=np.inf)[0])))
            others=[x for sx,samples in d.items() if sx!=sp for x in samples]
            if others:minb=min(minb,float(np.min(cKDTree(others).query(vs,p=np.inf)[0])))
    assert min(mina,minb)>1.,(mina,minb)
    frozen={r['source_id']:r for r in table(ROOT/'manifests/frozen-parameters.csv.gz')};assert set(frozen)==set(ids)
    nom=list(table(ROOT/'manifests/planned-parameters.csv.gz'))
    assert len(nom)==2630 and {r['source_id'] for r in nom}=={k for k,v in frozen.items() if v['nominal_or_reserve']=='nominal'}
    eligible=read(exp/'parity/summary.json')['passed']
    for host in eligible:
        q=read(exp/'parity'/host/'qualification.json');assert q['passed'] and q['runtime_matches_v110'] and len(q['cases'])==8
        assert all(c['passed'] for c in q['cases'].values()) and all(digest(exp/'software'/k)==v for k,v in q['deployed'].items())
    allidx={r['curve_id']:r for r in table(ROOT/'manifests/parameters.csv.gz')};assert not(set(allidx)&baseline.keys())
    assert len(allidx)==summary['all_successful_native_curves']
    curve_val=Draft202012Validator(read(ROOT/'schema/curve.schema.json'));fft_val=Draft202012Validator(read(ROOT/'schema/fft.schema.json'))
    curve_ids=set();maxerr=0.;actual_by_mode=defaultdict(lambda:defaultdict(list))
    hist=Counter();groups_by=defaultdict(set);physical_by=defaultdict(set);modehosts=read(exp/'metadata/sources.json')
    for shard,fs in sorted({(r['record_shard'],r['fft_shard']) for r in allidx.values()}):
        for line,(r,c) in enumerate(zip(jsonlines(ROOT/shard),jsonlines(ROOT/fs),strict=True),1):
            uid=r['curve_id'];idx=allidx[uid];g,v=ids[r['source_id']];p=r['inputs'];d=r['derived'];mem=r['corpus_membership'];sp=g['partition']
            assert uid not in curve_ids and uid==c['curve_id'] and idx['record_shard']==shard and int(idx['record_line'])==line;curve_ids.add(uid)
            if schema:curve_val.validate(r);fft_val.validate(c)
            assert r['split']['group_id']==c['group_id']==g['group_id']==idx['group_id'] and r['split']['partition']==c['partition']==idx['partition']==sp
            assert r['driver_parameters']==v['parameters'] and r['unknown']==[] and r['replay_ready']
            train=mem=='quota' and sp=='train';assert r['split']['training_allowed']==train and r['fft_training_ready']==train
            assert (sp=='sealed_test')==('/sealed_test/' in shard)==('/sealed_test/' in fs)
            y=np.asarray(r['flux']);raw=np.asarray(r['flux_native_W_m2']);x=np.asarray(r['phase'])
            assert np.array_equal(x,np.arange(512)/512-.5) and len(raw)==512 and np.isfinite(raw).all() and np.all(raw>0)
            assert np.array_equal(y,raw/np.median(raw)) and r['observation']['phase_zero']=='t0_supconj' and r['observation']['passband']=='Johnson:V'
            assert arrayhash(raw)==r['native_flux_sha256']==idx['raw_flux_sha256'] and arrayhash(y)==r['flux_sha256']==c['flux_sha256'] and arrayhash(x)==r['phase_sha256']==c['phase_sha256']
            z=np.empty(257,dtype='<c16');z.real=c['real'];z.imag=c['imaginary'];assert arrayhash(z,'<c16')==c['coeff_sha256']
            err=float(np.max(abs(np.fft.irfft(z*512,n=512)-y)));maxerr=max(maxerr,err)
            assert np.allclose(z,np.fft.rfft(y)/512,rtol=2e-14,atol=2e-16) and err<2e-12*max(1,max(y))
            assert r['host'] in eligible and r['phoebe_version']=='2.5.4'
            src=modehosts[r['metadata_ref']];assert src['driver_sha256']==r['physics_sha256']==digest(ROOT/src['driver_file']) and src['table_sha256']==r['table_sha256']
            assert all((ROOT/r[k]).exists() for k in ['source_registry_ref','runtime_environment_ref','factory_settings_ref','group_quality_ref'])
            physics=v['parameters']['native_physical_inputs'];q=p['radius_constraint']
            for star in ('primary','secondary'):
                a=p[star];pp=physics[star];assert near(a['spin_orbit_frequency_ratio'],pp['spin_ratio']) and near(a['gravity_darkening_bol'],pp['gravity_darkening']) and near(a['irradiation_reflection_fraction_bol'],pp['reflection_fraction'])
                assert near(d[star+'_requiv_over_a'],v['parameters']['radius_'+star])
                if a['atmosphere']=='ck2004':assert near(a['abundance_dex'],physics['metallicity_dex'])
                if a['atmosphere']=='blackbody':assert near(a['limb_darkening']['coefficients'][0],physics['blackbody_linear_ld']) and a['log10_He_H_by_number'] is None
                if a['atmosphere']=='tmap_sdO':assert near(a['log10_He_H_by_number'],v['parameters']['hot_loghefrac'])
            if p['geometry']=='contact':assert near(q['fillout_factor'],v['parameters']['fillout_factor']) and q['primary_requiv_over_a'] is None and q['secondary_requiv_over_a'] is None and near(p['envelope_abundance_dex'],physics['metallicity_dex'])
            if p['geometry']=='semi-detached':
                assert near(q['free_lobe_fraction'],g['free_lobe_fraction']) and near(idx[p['donor']+'_lobe_fraction'],1)
                free='primary' if p['donor']=='secondary' else 'secondary';assert near(idx[free+'_lobe_fraction'],q['free_lobe_fraction'])
            actual_by_mode[g['mode']][sp].append(features(idx));hist[mem,sp]+=1;groups_by[mem].add(g['group_id']);physical_by[mem].add(r['physical_design_id'])
    assert curve_ids==allidx.keys()
    actual_archive=actual_cross=float('inf')
    for mode,parts in actual_by_mode.items():
        for sp,vs in parts.items():
            actual_archive=min(actual_archive,float(np.min(trees[mode].query(vs,p=np.inf)[0])))
            others=[v for ss,vals in parts.items() if ss!=sp for v in vals]
            if others:actual_cross=min(actual_cross,float(np.min(cKDTree(others).query(vs,p=np.inf)[0])))
    assert min(actual_archive,actual_cross)>1.
    attempts=Counter();complete=Counter();outcomes={};failure_keys=set();qualified_graze=Counter();vectors=set()
    for sp in ('train','development','sealed_test','diagnostic'):
        for r in jsonlines(ROOT/f'manifests/physical-inputs/{sp}.jsonl.gz'):
            uid=r['curve_id'];assert uid not in vectors and r['split']['partition']==sp and allidx[uid]['source_id']==r['source_id']
            assert not any(k in r for k in ('phase','flux','flux_native_W_m2','native_auxiliary'));vectors.add(uid)
        for e in jsonlines(ROOT/f'manifests/attempts/{sp}.jsonl.gz'):
            g=parent[e['group_id']];assert g['partition']==sp and len(e['attempts'])==g['group_size']
            for m in e['attempts']:
                assert m['id'] not in outcomes;outcomes[m['id']]=m['ok'];attempts[g['stratum']]+=1
                if e['complete']:complete[g['stratum']]+=1
        for r in jsonlines(ROOT/f'refusals/native/{sp}.jsonl.gz'):
            assert r['id'] not in failure_keys and not r['ok'] and 'row' not in r;failure_keys.add(r['id'])
        for gq in jsonlines(ROOT/f'reports/group-quality/{sp}.jsonl.gz'):
            if gq['region']=='eccentric-grazing' and gq['membership']=='quota':
                target=gq['limiting_event'];other='secondary' if target=='primary' else 'primary';ev=gq['events']
                assert ev['inside'][target]['detected'] and ev['inside'][other]['detected'] and not ev['outside'][target]['detected'] and ev['outside'][other]['detected']
                qualified_graze[sp,target]+=1
    for r in jsonlines(ROOT/'refusals/infrastructure.jsonl.gz'):
        if r.get('ok') is False:
            assert r['id'] not in failure_keys;failure_keys.add(r['id'])
    assert set(allidx)==vectors and {r['source_id'] for r in allidx.values()}=={k for k,v in outcomes.items() if v}
    assert failure_keys=={k for k,v in outcomes.items() if not v}
    for s,spec in freeze['strata'].items():
        assert attempts[s]<=spec['max_native_attempts'] and complete[s]<=spec['target']
        if spec['quota'] and complete[s]<spec['target']:
            assert attempts[s]+spec['group_size']>spec['max_native_attempts'] or attempts[s]==spec['reserve_and_nominal_groups']*spec['group_size']
    assert len(outcomes)==summary['native_attempts'] and len(failure_keys)==summary['native_or_infra_errors']
    assert {k:len(v) for k,v in groups_by.items()}==summary['parent_groups'] and {k:len(v) for k,v in physical_by.items()}==summary['physical_configurations']
    pp=list(table(ROOT/'manifests/pilot-parameters.csv.gz'));assert len(pp)==120 and all(x['stage']=='pilot' and x['partition']=='train' and x['membership']=='quota' for x in pp)
    return dict(base_files_verified=oldsum,bundle_payload_files_verified=checksum_count,baseline_curve_ids=len(baseline),frozen_groups=len(parent),planned_or_reserve_curve_ids=len(ids),
                rejected_sobol_draws=sum(draw_class.values()),native_phase_flux_fft_verified=len(allidx),native_attempts_verified=len(outcomes),failure_records_verified=len(failure_keys),
                frozen_minimum_archive_distance=mina,frozen_minimum_cross_partition_distance=minb,realized_minimum_archive_distance=actual_archive,realized_minimum_cross_partition_distance=actual_cross,
                maximum_fft_roundtrip_error=maxerr,schema_validated=schema,qualified_hosts=eligible,pilot_usable=len(pp),grazing_verified_groups={f'{s}/{k}':v for (s,k),v in qualified_graze.items()})
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base',type=Path,default=ROOT.parent/'v1.1.0');ap.add_argument('--skip-schema',action='store_true')
    args=ap.parse_args();print(json.dumps(verify(args.base,schema=not args.skip_schema),indent=2))
