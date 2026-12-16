"""Verify and iterate the synthetic Ou 5 panels in this batch, without pickle or extraction."""
from pathlib import Path
import hashlib,io,json,zipfile
import numpy as np

ROOT=Path(__file__).resolve().parent

def panels():
    design={r["id"]:r for part in ("design","grid")
            for r in json.loads((ROOT/"inputs"/(part+".json")).read_text())}
    tables=json.loads((ROOT/"inputs/tables.json").read_text())
    index=json.loads((ROOT/"index.json").read_text())
    with zipfile.ZipFile(ROOT/"native.zip") as archive:
        assert set(archive.namelist())=={key+".npz" for key in index["checksums"]}
        for key,digest in index["checksums"].items():
            data=archive.read(key+".npz")
            assert hashlib.sha256(data).hexdigest()==digest
            row=design[key]
            with np.load(io.BytesIO(data),allow_pickle=False) as z:
                meta=json.loads(str(z["metadata"]))
                assert meta["group_id"]==key and meta["partition"]==row["partition"]
                assert meta["phase_zero"]=="t0_supconj" and meta["mesh"]==600
                assert all(meta["parameters"][k]==v for k,v in row["parameters"].items())
                assert meta["bands"]==row.get("bands",list(tables))
                phase=z["phase"]
                flux=z["flux_native_W_m2"]
                assert np.array_equal(phase,np.arange(512)/512-.5)
                assert flux.shape==(len(meta["bands"]),512)
                assert np.isfinite(flux).all() and np.min(flux)>0
                yield dict(phase=phase,metadata=meta,flux_native_W_m2=flux)
if __name__=="__main__":
    from collections import Counter
    counts=Counter()
    for row in panels():
        counts[row["metadata"]["partition"]]+=len(row["metadata"]["bands"])
    print(dict(counts))
    assert dict(counts)==json.loads((ROOT/"index.json").read_text())["curves"]
