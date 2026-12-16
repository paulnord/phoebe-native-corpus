"""Build row-aligned filter shards without changing or resampling the ten-band parent."""
import argparse, csv, gzip, hashlib, io, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/"multiband-10k-20261211"
PARENT = "c55e3b5ace11ee742a67e9beff1b92c3b239541e"
BANDS = ['2MASS:J', '2MASS:H', '2MASS:Ks', 'INTWFC:i']
GRID = np.arange(512,dtype="<f8") / 512 - .5
SHA = lambda data: hashlib.sha256(data).hexdigest()
TABLES = json.loads((ROOT/"provenance/table-manifest.json").read_text())
PHYSICAL = ["inputs","derived","driver_parameters","observation","group_id","mode","regime",
            "partition","neighborhood_id","region","variant","physics_commit","physics_sha256",
            "physical_design_id","phase_sha256","phoebe_version","sampling_details","proposed_projected_separation_ratio"]

def save(path, obj):
    path.write_text(json.dumps(obj,sort_keys=True,allow_nan=False,indent=2)+"\n")

def identical(v,w):
    if type(v) is dict:
        return v.keys()==w.keys() and all(identical(v[k],w[k]) for k in v)
    if type(v) is list:
        return len(v)==len(w) and all(identical(x,y) for x,y in zip(v,w))
    if isinstance(v,float):
        return bool(np.isclose(v,w,rtol=5e-12,atol=1e-14))
    return v==w

def validate(old, meta, raw, norm):
    key=old["group_id"]
    weights={b:TABLES[b]["weighting"] for b in BANDS}
    assert weights=={"2MASS:J":"energy","2MASS:H":"energy","2MASS:Ks":"energy","INTWFC:i":"photon"}
    assert old["observation"]["intensity_weighting"]=="energy"
    expected=dict(old,observation=dict(old["observation"],intensity_weighting="per-band",
                                       intensity_weighting_by_band=weights))
    aliases=meta.get("dataset_by_band",dict(zip(BANDS,("observed_lc","filter01_lc","filter02_lc","filter03_lc"))))
    for name in BANDS:
        setting="intens_weighting@"+aliases[name]+"@lc@dataset"
        assert meta["native_settings"][setting]["value"]==weights[name],(key,name)
    for field in PHYSICAL:
        assert identical(expected[field],meta[field]),(key,field)
    assert all(identical(v,meta["native_settings"][k]) for k,v in old["native_settings"].items()),key
    assert meta["passbands"]==BANDS
    assert meta["phase_sha256"]==SHA(GRID.tobytes())
    assert meta["curve_ids"]==[SHA(f"2mass-wfc-20261216/{key}/{b}".encode()) for b in BANDS]
    assert all(meta["table_sha256"][b]==TABLES[b]["sha256"] for b in BANDS)
    assert all(meta["table_sha256"][b]==old["table_sha256"][b] for b in ("Johnson:V","Bolometric:900-40000"))
    assert raw.dtype==np.dtype("<f8") and raw.shape==(len(BANDS),512) and np.isfinite(raw).all() and (raw>0).all()
    assert np.array_equal(np.median(raw,axis=-1),norm)
    assert meta["observation"]["exposure_s"]==0 and meta["observation"]["phase_zero"]=="t0_supconj"
    return key

def build(checkpoint, partial=False):
    assert SHA((OLD/"SHA256SUMS").read_bytes())=="2291a942872e698c04982905deafb80dbe21a60faa1e3d3f808bbada9d28d13e"
    hosts,coverage,role_count=Counter(),Counter(),Counter()
    ownership=defaultdict(set)
    counts,seen=set(),set()
    deviations=defaultdict(list)
    failures=[]
    for role in ("train","development"):
        rows=[]
        for path in sorted((OLD/"records"/role).glob("*.npz")):
            records=[]
            with np.load(path,allow_pickle=False) as old:
                assert old["passband"][0]=="Johnson:V" and np.array_equal(old["phase"],GRID)
                ids=old["group_id"].tolist()
                if partial and not any((checkpoint/(key+".npz")).exists() for key in ids):continue
                metadata=old["metadata"]
                vids=old["curve_id"][:,0]
                v=old["flux_native_W_m2"][:,0,:]/old["normalization_native_W_m2"][:,0,None]
                for j,key in enumerate(ids):
                    source=checkpoint/(key+".npz")
                    if not source.exists():
                        if partial:continue
                        failure=checkpoint/(key+".failure.json")
                        if not failure.exists():raise FileNotFoundError(source)
                        failures.append(json.loads(failure.read_text()))
                        continue
                    with np.load(source,allow_pickle=False) as native:
                        m=json.loads(native["metadata"].item())
                        a,n=native["flux_native_W_m2"],native["normalization_native_W_m2"]
                        assert np.array_equal(native["phase"],GRID)
                    assert key==validate(json.loads(metadata[j]),m,a,n)
                    assert role==m["partition"] and key not in seen
                    seen.add(key)
                    m["parent_V_curve_id"]=str(vids[j])
                    m.setdefault("dataset_by_band",dict(zip(BANDS,('observed_lc', 'filter01_lc', 'filter02_lc', 'filter03_lc'))))
                    m["native_flux_sha256"]=[SHA(x.tobytes()) for x in a]
                    records.append((a,n,m))
                    ownership[m["neighborhood_id"]].add(role)
                    role_count[role]+=1
                    hosts[m["host"]]+=1
                    coverage[(role,m["region"],m["mode"],m["inputs"]["primary"]["atmosphere"])]+=1
                    for i,band in enumerate(BANDS):
                        cid=m["curve_ids"][i]
                        assert cid not in counts
                        counts.add(cid)
                        rows.append((cid,role,key,band,512,path.name,j,i,str(vids[j]),m["neighborhood_id"]))
                        deviations[band].append(float(np.sqrt(np.mean((a[i]/n[i]-v[j])**2))))
                if partial or len(records)!=len(ids):continue
                raw,norm,metas=zip(*records)
                dest=ROOT/"records"/role/path.name
                dest.parent.mkdir(exist_ok=True,parents=True)
                np.savez_compressed(dest,phase=GRID,passband=BANDS,protected_split=role,group_id=ids,
                         curve_id=[m["curve_ids"] for m in metas],
                         metadata=[json.dumps(m,separators=(",",":"),sort_keys=True,allow_nan=False) for m in metas],
                         flux_native_W_m2=np.stack(raw),normalization_native_W_m2=np.stack(norm))
        if not partial:
            buf=io.StringIO()
            writer=csv.writer(buf,lineterminator="\n")
            writer.writerow("curve_id protected_split protected_group passband native_phase_count file design_row band_row parent_V_curve_id neighborhood_id".split())
            writer.writerows(sorted(rows))
            (ROOT/"index"/(role+".csv.gz")).write_bytes(gzip.compress(buf.getvalue().encode(),mtime=0))
    print("Validated settings",dict(role_count),"by host",dict(hosts),flush=True)
    assert all(len(v)==1 for v in ownership.values())
    if partial:return
    save(ROOT/"provenance/native-failures.json",failures)
    if failures:raise RuntimeError("Inspect all refused settings before publishing the extension.")
    assert role_count=={"train":8000,"development":2000} and len(counts)==(10000*len(BANDS))
    summary=dict(parent=PARENT,parent_batch=OLD.name,passbands=BANDS,profiles=role_count,settings=len(seen),
                 curves=len(counts),hosts=hosts,unique_neighborhoods=len(ownership),cross_role_neighborhoods=0,
                 phase_sha256=SHA(GRID.tobytes()),native_failures=len(failures),unsupported_combinations=[],
                 coverage=[dict(split=r,region=z,geometry=g,primary_atmosphere=a,settings=n) for (r,z,g,a),n in sorted(coverage.items())],
                 normalized_rms_vs_parent_V={b:dict(zip(("min","median","max"),map(float,np.quantile(v,[0,.5,1])))) for b,v in deviations.items()})
    save(ROOT/"summary.json",summary)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("checkpoint",type=Path)
    ap.add_argument("--partial",action="store_true")
    args=ap.parse_args()
    build(args.checkpoint,args.partial)
