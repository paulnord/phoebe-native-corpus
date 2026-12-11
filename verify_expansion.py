"""Verify the local append-only release, including split isolation and both flux arrays."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from load_corpus import BUNDLE


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def sums(directory):
    names = set()
    for line in (directory/'SHA256SUMS').read_text().splitlines():
        wanted, name = line.split('  ', 1)
        require(name not in names and digest(directory/name)==wanted, name)
        names.add(name)
    return len(names)


def pairs(path):
    with gzip.open(path,'rt') as stream:
        for line in stream:
            yield json.loads(line)


def features(r):
    z = [float(r[k]) for k in ('period_d','q_M2_over_M1','M1_Msun','T1_K','T2_K','R1_over_a','R2_over_a')]
    return [math.log(v)/scale for v,scale in zip(z,[.18,.13,.18,.085,.085,.1,.1])] + [float(r['eccentricity'])/.055]


def verify(root=BUNDLE, *, schema=False, checksum=True):
    root=Path(root)
    files=sums(root) if checksum else 0
    baseline=root/'base/v1.0.0'
    old_file_count=sums(baseline)
    def rows(p):
        with gzip.open(p,'rt') as stream:
            return {r['curve_id']:r for r in csv.DictReader(stream)}
    old=rows(baseline/'manifests/curves.csv.gz')
    allrows=rows(root/'manifests/curves.csv.gz')
    summary=json.loads((root/'inventory/summary.json').read_text())
    require(len(old)==50638 and len(allrows)==summary['corpus_all_native_curves'],'combined index count')
    archive=defaultdict(list)
    for uid, r in old.items():
        target=allrows[uid]
        require(all(target[k]==v if k!='shard' else target[k]=='base/v1.0.0/'+v for k,v in r.items()),('changed original',uid))
        archive[(r['geometry'],r['donor'])].append(features(r))
    require(sum(r['partition']=='sealed_test' for r in old.values())==9438,'immutable sealed count')
    archive_trees={k:cKDTree(v) for k,v in archive.items()}
    newids=set(allrows)-old.keys()
    split_by_group={}
    split_by_cell={}
    for uid, r in allrows.items():
        g=r['group_id'];sp=r['partition']
        require(split_by_group.setdefault(g,sp)==sp,('mixed group',g))
        if uid in newids:
            require(split_by_cell.setdefault(r['neighborhood_id'],sp)==sp,('mixed neighborhood',uid))
    materialized=set()
    sampled=defaultdict(lambda:defaultdict(list))
    membership=Counter();worst=0.
    qualified=json.loads((root/'expansion/parity/summary.json').read_text())['passed']
    physics=json.loads((root/'expansion/metadata/sources.json').read_text())
    if schema:
        from jsonschema import Draft202012Validator
        curve_schema=Draft202012Validator(json.loads((root/'schema/curve.schema.json').read_text()))
        fft_schema=Draft202012Validator(json.loads((root/'schema/fft.schema.json').read_text()))
    shards={allrows[u]['shard']:allrows[u]['fft_shard'] for u in newids}
    f64=lambda a:hashlib.sha256(np.asarray(a,dtype='<f8').tobytes()).hexdigest()
    for shard,fs in sorted(shards.items()):
        for i,(r,coeff) in enumerate(zip(pairs(root/shard),pairs(root/fs),strict=True),1):
            uid=r['curve_id'];idx=allrows[uid]
            if schema:
                curve_schema.validate(r);fft_schema.validate(coeff)
            require(uid not in materialized and idx['shard']==shard and int(idx['line'])==i and coeff['curve_id']==uid,('index',uid))
            materialized.add(uid);membership[idx['membership']]+=1
            x=np.asarray(r['phase']);raw=np.asarray(r['flux_native_W_m2']);y=np.asarray(r['flux'])
            require(np.array_equal(x,np.arange(512)/512-.5) and np.array_equal(raw/np.median(raw),y) and np.all(np.isfinite(raw)&(raw>0)),('native samples',uid))
            require(f64(x)==r['phase_sha256']==coeff['phase_sha256'] and f64(raw)==r['native_flux_sha256'] and f64(y)==r['flux_sha256']==coeff['flux_sha256'],('array digest',uid))
            z=np.empty(len(coeff['real']),dtype='<c16');z.real=coeff['real'];z.imag=coeff['imaginary']
            require(z.shape==(257,) and hashlib.sha256(z.astype('<c16').tobytes()).hexdigest()==coeff['coeff_sha256'],('spectrum digest',uid))
            delta=float(max(abs(np.fft.irfft(z*512,n=512)-y)));worst=max(worst,delta)
            require(np.allclose(np.fft.rfft(y)/512,z,rtol=2e-14,atol=2e-16) and delta<2e-12*max(1,max(y)),('FFT reconstruction',uid))
            require(idx['partition']==r['split']['partition']==coeff['partition'] and idx['group_id']==coeff['group_id']==r['split']['group_id'],('split',uid))
            train = idx['partition'] == 'train' and idx['membership'] == 'quota'
            require(r['split']['training_allowed'] == train and r['fft_training_ready'] == train
                    and int(idx['training_allowed']) == train and int(idx['fft_training_ready']) == train, ('training eligibility', uid))
            reg=physics[r['metadata_ref']]
            require(r['host'] in qualified and r['table_sha256']==reg['table_sha256'] and r['physics_sha256']==reg['driver_sha256'] and digest(root/reg['driver_file'])==reg['driver_sha256'],('provenance',uid))
            require(r['observation']['phase_zero']=='t0_supconj' and r['observation']['passband']=='Johnson:V' and r['phase_grid']['distinct_orbital_phases']==512 and not r['phase_grid']['repeated_orbital_endpoint'],('grid metadata',uid))
            require((root/r['factory_settings_ref']).is_file() and (root/r['runtime_environment_ref']).is_file(),('reference',uid))
            group=r['inputs']['radius_constraint']
            if idx['geometry']=='contact':
                require(group['fillout_factor'] is not None and group['primary_requiv_over_a'] is None and group['secondary_requiv_over_a'] is None,('contact constraint',uid))
            if idx['geometry']=='semi-detached':
                require(group['free_lobe_fraction'] is not None and 0<group['free_lobe_fraction']<1,('semi-detached constraint',uid))
            sampled[(idx['geometry'],idx['donor'])][idx['partition']].append(features(idx))
    require(materialized==newids and membership['quota']==summary['quota_successes'] and membership['partial_group']==summary['supplementary_successes'],'all successful native arrays')
    d_archive=float('inf');d_fresh=float('inf')
    for geom,d in sampled.items():
        for sp,x in d.items():
            d_archive=min(d_archive,float(np.min(archive_trees[geom].query(x,p=np.inf)[0])))
            others=[v for kk,vs in d.items() if kk!=sp for v in vs]
            if others:d_fresh=min(d_fresh,float(np.min(cKDTree(others).query(x,p=np.inf)[0])))
    require(d_archive>1 and d_fresh>1,('neighborhood exclusion',d_archive,d_fresh))
    attempts=Counter();refusal_ids=set();success_ids=set();logged_refusals=set()
    for sp in ('train','development','sealed_test'):
        for e in pairs(root/'expansion/manifests/attempts'/f'{sp}.jsonl.gz'):
            require(e['partition']==sp,('attempt partition',e['group_id']))
            for m in e['attempts']:
                bag=success_ids if m['ok'] else refusal_ids
                require(m['id'] not in bag,('duplicate native attempt',m['id']))
                bag.add(m['id']);attempts[e['stratum']]+=1
        for m in pairs(root/'expansion/refusals'/sp/'native.jsonl.gz'):
            require(m['id'] in refusal_ids and m['id'] not in logged_refusals and not m['ok'] and 'row' not in m,('refusal',m['id']))
            logged_refusals.add(m['id'])
    require(refusal_ids == logged_refusals and len(refusal_ids) == summary['native_refusals'], 'native refusal log coverage')
    require(not (refusal_ids & success_ids) and {allrows[u]['source_id'] for u in newids}==success_ids,'refusal isolation')
    freeze=json.loads((root/'expansion/plan/freeze.json').read_text())
    require(all(n<=freeze['strata'][s]['max_native_attempts'] for s,n in attempts.items()),'native-attempt ceiling')
    return dict(base_files_verified=old_file_count,bundle_files_verified=files,base_rows_unchanged=len(old),sealed_base_rows_unchanged=9438,
                expansion_curves_verified=len(materialized),separate_native_refusals=len(refusal_ids),distinct_new_neighborhoods=len(split_by_cell),
                minimum_archive_distance=d_archive,minimum_between_new_partitions_distance=d_fresh,exclusion_distance=1.,
                maximum_full_fft_reconstruction_error=worst,schema_validated=schema)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--schema',action='store_true',help='Validate each new curve and Fourier target against the JSON schemas.')
    opts=p.parse_args()
    print(json.dumps(verify(schema=opts.schema),indent=2))
