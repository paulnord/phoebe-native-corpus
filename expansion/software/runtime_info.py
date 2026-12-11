"""Capture the numerical libraries and CPU dispatch selected on this worker."""
from common import *
set_env('ordinary')
import ctypes,platform,sys
import numpy as np
from numpy._core._multiarray_umath import __cpu_features__
import scipy.linalg,phoebe,libphoebe
maps={line.split()[-1] for line in open('/proc/self/maps') if 'openblas' in line}
blas=[]
for filename in sorted(maps):
    lib=ctypes.CDLL(filename);kernels=[]
    for tag in ('scipy_openblas_get_corename64_','scipy_openblas_get_corename','openblas_get_corename64_','openblas_get_corename'):
        if hasattr(lib,tag):
            f=getattr(lib,tag);f.restype=ctypes.c_char_p;kernels.append(f().decode())
    blas.append(dict(file=Path(filename).name,sha256=filehash(filename),kernels=kernels))
libdir=Path('/usr/lib/x86_64-linux-gnu')
print(json.dumps(dict(host=platform.node().split('.')[0],cpu=next(l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')),python=sys.version,
    interpreter_sha256=filehash(sys.executable),phoebe_version=phoebe.__version__,libphoebe_sha256=filehash(libphoebe.__file__),scipy_version=scipy.__version__,
    numpy_version=np.__version__,enabled_numpy_features=sorted(k for k,v in __cpu_features__.items() if v),blas=blas,
    standard_libraries={n:filehash(libdir/n) for n in ('libc.so.6','libm.so.6','libstdc++.so.6')},
    environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_CORETYPE','NPY_DISABLE_CPU_FEATURES')})))
