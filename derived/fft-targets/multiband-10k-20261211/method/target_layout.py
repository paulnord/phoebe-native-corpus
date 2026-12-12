"""Provenance fields and original-curve-ID index for partitioned FFT targets."""
import csv
import gzip
import io
from pathlib import Path

import numpy as np

TARGET_DIR = Path('derived/fft-targets')
INDEX_FIELDS = ('curve_id', 'protected_split', 'protected_group', 'native_phase_count', 'file', 'row')


def conventions(spec, split, n, k):
    return dict(source_corpus=spec['corpus'], source_release=spec['release'], source_revision=spec['commit'],
                protected_split=split, native_phase_count=n, phase_zero=spec['phase_zero'],
                phase_grid='j/N orbital cycles for j=0,...,N-1; all distinct native phases, phase zero first',
                endpoint_policy='Omit only the recorded repeated final orbital endpoint; retain the first sample.',
                phase_points_held_out=0, flux_normalization='archived flux / median over all retained native phases',
                fft_harmonics=k,
                fft_scaling='F[k]=sum_j flux[j]*exp(-2*pi*i*j*k/N); mean=Re(F[0])/N, cos[k]=2*Re(F[k])/N, sin[k]=-2*Im(F[k])/N',
                coefficient_order=f'mean, cos[1..{k}], sin[1..{k}]')


def write_index(folder):
    rows=[]
    for path in sorted(folder.glob('*.npz')):
        with np.load(path,allow_pickle=False) as z:
            split=z['protected_split'].item()
            n=z['native_phase_count'].item()
            if split not in ('train','development') or path.name!=f'{split}-{n}.npz':
                raise ValueError(f'Unexpected target partition or grid in {path}')
            rows.extend((cid,split,g,n,path.name,i)
                        for i,(cid,g) in enumerate(zip(z['curve_id'].tolist(),z['group'].tolist(),strict=True)))
    rows.sort()
    if not rows or len({r[0] for r in rows})!=len(rows):
        raise ValueError('The target index requires a unique original curve_id for every row')
    with (folder/'index.csv.gz').open('xb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as packed:
            with io.TextIOWrapper(packed,encoding='utf-8',newline='') as stream:
                writer=csv.writer(stream)
                writer.writerow(INDEX_FIELDS)
                writer.writerows(rows)
