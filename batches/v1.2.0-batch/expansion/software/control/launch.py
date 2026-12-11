from pathlib import Path
import collections,csv,gzip,hashlib,io,json,os,sys,time
base=Path.home()/'phoebe-native-corpus/v1.2.0-batch'
exp=base/'expansion'
work=base.parent/'.sampling-v1.2.0'
def load(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for _ in range(600):
    try:
        plan=load(exp/'plan/freeze.json')
        hosts={h:load(exp/'parity'/h/'qualification.json') for h in ('cabbage','ada','boole','somerville')}
        if all(row.get('deployed') and all(digest(exp/'software'/path)==expected for path,expected in row['deployed'].items()) for row in hosts.values()):break
    except (FileNotFoundError,json.JSONDecodeError):pass
    time.sleep(1)
else:raise RuntimeError('Missing frozen design or current reference checks')
passed=[h for h,v in hosts.items() if v['passed']]
assert passed and sum(s['pilot'] for s in plan['strata'].values())==120
assert sum(s['target'] for s in plan['strata'].values() if s['quota'])==2600
assert digest(exp/'plan/candidates.jsonl.gz')==plan['candidate_file_sha256']
assert digest(base/'manifests/frozen-parameters.csv.gz')==plan['manifest_sha256']
result={'passed':passed,'excluded':[h for h in hosts if h not in passed],'hosts':{h:{k:v for k,v in stats.items() if k not in ('deployed','cases')} for h,stats in hosts.items()},'shared_cases':list(hosts[passed[0]]['cases']),'reference_files':'expansion/parity/<host>/qualification.json','dispatch_qualified_unix':time.time()}
(exp/'parity/summary.json').write_text(json.dumps(result,indent=2)+'\n')
dest=base/'manifests/planned-parameters.csv.gz'
with gzip.open(base/'manifests/frozen-parameters.csv.gz','rt') as src, dest.open('wb') as buf,gzip.GzipFile(filename='',fileobj=buf,mode='wb',mtime=0) as zipped,io.TextIOWrapper(zipped,encoding='utf8',newline='') as out:
    inp=csv.DictReader(src);writer=csv.DictWriter(out,fieldnames=inp.fieldnames+['status']);writer.writeheader()
    tally=collections.Counter()
    for row in inp:
        if row['nominal_or_reserve']=='nominal':
            writer.writerow(dict(**row,status='planned'));tally[row['stratum']]+=1
assert all(tally[k]==s['target'] for k,s in plan['strata'].items())
(base/'manifests/plan-summary.json').write_text(json.dumps({'planned_file_sha256':digest(dest),'nominal_counts':tally,'frozen_file_sha256':plan['manifest_sha256'],'freeze_sha256':digest(exp/'plan/freeze.json')},indent=2)+'\n')
print('Published frozen parameter manifests. Start coordinator on',passed,flush=True)
py=str(Path.home()/'scratch/sz-her-native-pQYptUBk/.venv/bin/python')
os.execve(py,[py,'-B',str(exp/'software/coordinate.py')],dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1'))
