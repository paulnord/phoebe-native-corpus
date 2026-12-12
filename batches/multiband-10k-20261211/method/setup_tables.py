from common import ROOT, HASHES, filehash, read
import os
tables=read(ROOT/'inputs/table-manifest.json')
for regime in HASHES:
    folder=ROOT/('pb-'+regime)
    folder.mkdir(exist_ok=True)
    for band,entry in tables.items():
        src=ROOT/'tables'/entry['file']
        assert filehash(src)==entry['sha256'],band
        dest=folder/src.name
        if not dest.is_symlink(): dest.symlink_to(src)
        assert dest.resolve()==src
    previous=read(ROOT.parent/'v1.2.0-batch'/'environment'/(regime+'.json'))['tables']
    for band,expected in HASHES[regime].items():
        src=previous[band]['path']
        assert filehash(src)==expected
        dest=folder/os.path.basename(src)
        if not dest.is_symlink(): dest.symlink_to(src)
        assert dest.resolve().samefile(src)
