"""Run the shared v1.1.0 cases and compare the native output to its archived reference."""
from common import *
import platform
import subprocess
import sys

set_env('ordinary')
import numpy as np

host = platform.node().split('.')[0]
refs = ROOT/'references'
out = ROOT/'parity-evidence'
out.mkdir(exist_ok=True)
limits = dict(max_absolute=1e-8, rms=1e-9)
def invoke(cmd, *, data=None, regime='ordinary'):
    set_env(regime)
    result=subprocess.run([sys.executable,'-B',*map(str,cmd)], input=data, capture_output=True, env=os.environ.copy())
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors='replace')[-1400:] + result.stdout.decode(errors='replace')[-150:])
    return json.loads(result.stdout)

worker=ROOT/'software/worker.py'
deployed={name:filehash(ROOT/'software'/name) for name in
          ('worker.py','node.py','native_inputs.py','science.py','common.py','pinned/ordinary.py','pinned/hot.py','pinned/native_planck.py')}
profile=sha(pack(deployed))[:14]
for regime in ('ordinary','hot'):
    write(out/(regime+'.json'),invoke([worker,'preflight',regime],regime=regime))
runtime=invoke([ROOT/'software/runtime_info.py'])
write(out/'runtime.json',runtime)
expected=read(refs/'runtime'/f'{host}.json')
fields=('phoebe_version','numpy_version','scipy_version','libphoebe_sha256','interpreter_sha256','enabled_numpy_features','blas','environment')
matched=all(runtime[k]==expected[k] for k in fields)
cases={}
for path in sorted(refs.glob('*.job.json')):
    name=path.name[:-9]
    job=read(path);gold=read(refs/(name+'.expected.json'))
    job['group']['group_id']+='-'+profile
    for member in job['group']['members']:member['id']+='-'+profile
    answer=invoke([worker,'run'],data=pack(job),regime=job['group']['regime'])
    if not answer['complete']:
        cases[name]=dict(passed=False,errors=[v.get('error') for v in answer['results']]);continue
    row=answer['results'][0]['row'];d=np.asarray(row['flux'])-gold['flux']
    native=(np.asarray(row['flux_native_W_m2'])-gold['flux_native_W_m2'])/np.median(gold['flux_native_W_m2'])
    peak=float(np.max(abs(d)));rms=float(np.sqrt(np.mean(d*d)));raw_peak=float(np.max(abs(native)))
    passed=(peak<=limits['max_absolute'] and rms<=limits['rms'] and raw_peak<=limits['max_absolute'] and
            row['phase']==gold['phase'] and row['table_sha256']==gold['table_sha256'] and row['observation']['phase_zero']=='t0_supconj')
    cases[name]=dict(passed=bool(passed),max_absolute=peak,rms=rms,max_raw_difference_over_median=raw_peak,
                     raw_exact=row['native_flux_sha256']==gold['native_flux_sha256'],relative_exact=row['flux_sha256']==gold['flux_sha256'],
                     native_flux_sha256=row['native_flux_sha256'],flux_sha256=row['flux_sha256'],phase_sha256=row['phase_sha256'])
for name,relative,regime in [('historical-contact','contact.json','ordinary'),('historical-tmap','sealed_test/hot.json','hot')]:
    result=invoke([refs/'archived/run.py',refs/'archived'/relative,refs/'archived/sources.json'],regime=regime)
    cases[name]=dict(passed=result['exact'],**result)
write(out/'qualification.json',dict(host=host,passed=matched and all(i['passed'] for i in cases.values()),
        runtime_matches_v110=matched,tolerances=limits,cases=cases,deployed=deployed))
