import time,itertools,concurrent.futures as cf,subprocess,shlex,base64,io
from inventory import *
import numpy as np
hosts=['cabbage','ada','boole','somerville']
def command(h,mode,src='panel',opts=()):
    interp='~/phoebe-corpus-compute/v1.1.0/runtime/.venv/bin/python' if h=='somerville' else '~/scratch/sz-her-native-pQYptUBk/.venv/bin/python'
    cmd=['nice','-n','6',os.path.expanduser(interp),str(Path.cwd()/'software'/(src+'.py')),mode,*opts]
    return cmd if h=='cabbage' else ['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=15',h,shlex.join(cmd)]
def pilot(item):
    h,(k,g)=item
    dest=Path('pilot')/(h+'-'+g['group_id'])
    if Path(str(dest)+'.'+src+'.npz').is_file():return
    t=time.time()
    with open(str(dest)+'.'+src+'.log','w') as fp:
        proc=subprocess.run(command(h,g['regime'],src),input=json.dumps(g)+'\n',text=True,stdout=subprocess.PIPE,stderr=fp,check=True)
    r,=[json.loads(x[6:]) for x in proc.stdout.splitlines() if x.startswith('PANEL ')]
    print(h,k,src,round(time.time()-t,2),r['ok'],r.get('detail','')[:160],flush=True)
    if r['ok']:
        raw=base64.b64decode(r.pop('payload'))
        Path(str(dest)+'.'+src+'.npz').write_bytes(raw)
    Path(str(dest)+'.'+src+'.json').write_text(json.dumps(r))
if __name__=='__main__':
    src=sys.argv[1]
    selected=json.load(open('inputs/pilot.json'))
    Path('pilot').mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(16) as ex:
        list(ex.map(pilot,((h,x) for x in selected.items() for h in hosts)))
