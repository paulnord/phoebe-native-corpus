"""Read a native sampling batch with whole-curve partition boundaries."""
import csv
import gzip
import json
from itertools import islice
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PARTITIONS=('train','development','sealed_test','diagnostic')
MEMBERSHIPS=('quota','partial_group','quality_rejected','diagnostic')

def iter_parameters(partition='train', *, membership='quota', root=ROOT):
    """Yield flux-free CSV rows for the chosen partition and membership."""
    if partition not in PARTITIONS or membership not in MEMBERSHIPS:
        raise ValueError('Unknown partition or membership')
    with gzip.open(Path(root)/'manifests/parameters.csv.gz','rt',newline='') as stream:
        for row in csv.DictReader(stream):
            if row['partition']==partition and row['membership']==membership:
                yield row

def iter_curves(partition='train', *, membership='quota', root=ROOT):
    """Stream full native rows. Reading sealed data requires choosing sealed_test."""
    if partition not in PARTITIONS or membership not in MEMBERSHIPS:
        raise ValueError('Unknown partition or membership')
    folder=Path(root)
    if membership in ('partial_group','quality_rejected'):
        folder=folder/'supplementary'
    for shard in sorted((folder/'records'/partition).glob('*.jsonl.gz')):
        with gzip.open(shard,'rt') as stream:
            for line in stream:
                row=json.loads(line)
                if row['split']['partition']!=partition:
                    raise ValueError(f'Wrong partition in {shard}')
                if row['corpus_membership']==membership:
                    yield row

def get_curve(curve_id, *, partition='train', membership='quota', fft=False, root=ROOT):
    """Look up a native curve or its one-sided spectrum in its declared partition."""
    for entry in iter_parameters(partition,membership=membership,root=root):
        if entry['curve_id']!=curve_id:
            continue
        field='fft_shard' if fft else 'record_shard'
        if not entry[field]:
            raise ValueError('Native generation is in progress and the final shards are being assembled')
        with gzip.open(Path(root)/entry[field],'rt') as stream:
            row=json.loads(next(islice(stream,int(entry['record_line'])-1,None)))
        if row['curve_id']!=curve_id:
            raise ValueError('Index and shard disagree')
        return row
    raise KeyError(curve_id)
