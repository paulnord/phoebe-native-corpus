"""Stable identifiers and atomic files for the local native expansion."""
import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_COMMIT = 'cacfc76d96b43d1d12910ffd3c6f9c264e86c4dc'
SEED = 2026121101
BANDS = ('Johnson:V','Bolometric:900-40000')
HASHES = {
 'ordinary': dict(zip(BANDS,['bd8fd19ad8cf1ec4d3f0125e4b35941af2b4f077f88e810c4824dffcf35d3cc4','fa931d53c5184ed92a7118d7fc1bdf147d9a0f03bd851ee59968fe550fd7c9c1'])),
 'hot': dict(zip(BANDS,['90df54d131cd770628a6d06d7ec9c2c9206bd2b41449820f0d713610bdf0f469','f26d83cffda340f3f3daeb482c0689cb4380b19abd94ac58bfda1ab1134e906e']))}
DRIVERS = {'ordinary':'a6f9e30292245dcdebdebccd586a7e0582654094cf3c8dfce963094e742200b2',
 'hot':'16d950f296d18977baef132ef0742ae686e20a3a650124f13e49c81f2a708324'}
COMMITS = {'ordinary':'59b7b102bf5b7f91f4a49fe520788d528a4b0f7e','hot':'1e4d638ecbed95cdb27f137b3de43befae40dac0'}
def pack(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,ensure_ascii=True,separators=(',',':')).encode()
def sha(data):
    return hashlib.sha256(data).hexdigest()
def filehash(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(data);f.flush();os.fsync(f.fileno());name=f.name
    os.replace(name,path)
def write(path,obj):
    atomic(path,pack(obj)+b'\n')
def read(path):
    return json.loads(Path(path).read_bytes())
def set_env(regime):
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
        os.environ[k]='1'
    os.environ.update(PHOEBE_ENABLE_PLOTTING='FALSE',PHOEBE_ENABLE_ONLINE_PASSBANDS='FALSE',PHOEBE_ENABLE_MPI='FALSE',PHOEBE_MULTIPROC_NPROCS='0')
    if os.uname().nodename.split('.')[0]=='somerville':
        os.environ['OPENBLAS_CORETYPE']='Haswell'
        os.environ['NPY_DISABLE_CPU_FEATURES']='X86_V4,AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL'
    if regime=='hot':
        os.environ['PHOEBE_PBDIR']=str(Path.home()/'phoebe-corpus-compute/v1.1.0/hot_tables')
    else:os.environ.pop('PHOEBE_PBDIR',None)
