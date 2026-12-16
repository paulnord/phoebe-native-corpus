"""Iterate validated native panels. Optionally join the ten-band parent in the same checkout."""
from pathlib import Path
import argparse, csv, gzip, hashlib, json
from collections import Counter, defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent
BANDS = ['2MASS:J', '2MASS:H', '2MASS:Ks', 'INTWFC:i']
GRID = np.arange(512, dtype="<f8")/512-.5


def panels(split, parent=False):
    if split not in ("train", "development"):
        raise ValueError("Unknown source split")
    tables=json.loads((ROOT/"provenance/table-manifest.json").read_text())
    index=ROOT/"index"/(split+".csv.gz")
    with gzip.open(index,"rt") as f:
        rows={(r["file"],int(r["design_row"]),int(r["band_row"])):r for r in csv.DictReader(f)}
    assert len(rows)==(8000*len(BANDS) if split=="train" else 2000*len(BANDS))
    for path in sorted((ROOT/"records"/split).glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            assert np.array_equal(z["phase"], GRID) and z["passband"].tolist()==BANDS
            assert z["protected_split"].item()==split
            flux,med=z["flux_native_W_m2"],z["normalization_native_W_m2"]
            assert flux.dtype==np.dtype("<f8") and flux.shape[1:]==(len(BANDS),512)
            assert np.isfinite(flux).all() and (flux>0).all()
            assert np.array_equal(np.median(flux,axis=-1),med)
            names=z["passband"].tolist()
            groups=z["group_id"].tolist()
            ids=z["curve_id"].tolist()
            metas=[json.loads(s) for s in z["metadata"]]
            for j,m in enumerate(metas):
                assert groups[j]==m["group_id"] and ids[j]==m["curve_ids"] and m["partition"]==split
                for b,name in enumerate(names):
                    r=rows.pop((path.name,j,b))
                    assert r["curve_id"]==ids[j][b] and r["passband"]==name and int(r["native_phase_count"])==512
                    assert r["protected_split"]==split and r["protected_group"]==groups[j]
                    assert r["neighborhood_id"]==m["neighborhood_id"] and r["parent_V_curve_id"]==m["parent_V_curve_id"]
                    assert tables[name]["sha256"]==m["table_sha256"][name]
                    weight=tables[name]["weighting"]
                    assert weight==("photon" if name=="INTWFC:i" else "energy")
                    assert m["observation"]["intensity_weighting_by_band"][name]==weight
                    label=m["dataset_by_band"][name]
                    assert m["native_settings"]["intens_weighting@"+label+"@lc@dataset"]["value"]==weight
                    assert hashlib.sha256(flux[j,b].tobytes()).hexdigest()==m["native_flux_sha256"][b]
        if parent:
            parent_path=ROOT.parent/"multiband-10k-20261211"/"records"/split/path.name
            with np.load(parent_path,allow_pickle=False) as p:
                assert p["protected_split"].item()==split and np.array_equal(p["phase"],GRID)
                assert p["group_id"].tolist()==groups and p["passband"][0]=="Johnson:V"
                assert p["curve_id"][:,0].tolist()==[m["parent_V_curve_id"] for m in metas]
                for m,other in zip(metas, p["metadata"],strict=True):
                    previous=json.loads(other)
                    for field in ("driver_parameters","neighborhood_id","mode","region","phase_sha256","variant"):
                        assert m[field]==previous[field]
                names=p["passband"].tolist()+names
                ids=[u+v for u,v in zip(p["curve_id"].tolist(),ids,strict=True)]
                flux=np.concatenate([p["flux_native_W_m2"],flux],axis=1)
                med=np.concatenate([p["normalization_native_W_m2"],med],axis=1)
        for j,key in enumerate(groups):
            yield dict(group_id=key,phase=GRID,passbands=names,curve_ids=ids[j],metadata=metas[j],
                       flux_native_W_m2=flux[j],normalization_native_W_m2=med[j])
    assert not rows


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--parent",action="store_true")
    args=parser.parse_args()
    seen=set()
    unique=set()
    roles=defaultdict(set)
    totals=Counter()
    for split in ("train","development"):
        for panel in panels(split,args.parent):
            gid=panel["group_id"]
            assert gid not in seen
            seen.add(gid)
            unique.update(panel["curve_ids"])
            roles[panel["metadata"]["neighborhood_id"]].add(split)
            totals[split]+=1
    assert all(len(v)==1 for v in roles.values())
    assert len(unique)==((10000*(len(BANDS)+10)) if args.parent else (10000*len(BANDS)))
    assert totals=={"train":8000,"development":2000}
    print("Verified",len(seen),"settings,",len(unique),"curves,",dict(totals))
