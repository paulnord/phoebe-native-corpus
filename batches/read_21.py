"""Read all 21 paired bands without concatenating the full corpus in memory."""
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BATCHES = (
    "multiband-10k-20261211",
    "survey3-20261215",
    "filters-20261216",
    "2mass-wfc-20261216",
)
SPLITS = {"train": 8000, "development": 2000}
GRID = np.arange(512, dtype=np.float64) / 512 - .5


def panels(split):
    """Yield one complete physical setting, with all native W/m² fluxes and applied inputs."""
    if split not in SPLITS:
        raise ValueError("Use train or development.")
    paths = [ROOT / batch / "records" / split for batch in BATCHES]
    shards = [sorted(p.name for p in folder.glob("*.npz")) for folder in paths]
    if not shards[0] or not all(s == shards[0] for s in shards):
        raise ValueError("Missing or misaligned batch shards. Check out all four batches.")
    seen = set()
    for name in shards[0]:
        with ExitStack() as stack:
            files = [stack.enter_context(np.load(path / name, allow_pickle=False)) for path in paths]
            groups = files[0]["group_id"].tolist()
            bands = [str(b) for z in files for b in z["passband"]]
            if len(set(bands)) != 21 or len(bands) != 21 or bands[0] != "Johnson:V":
                raise ValueError(f"Unexpected filter panel in {name}")
            for z in files:
                if (z["protected_split"].item() != split or z["group_id"].tolist() != groups or
                        not np.array_equal(z["phase"], GRID)):
                    raise ValueError(f"Unpaired group, split or phase in {name}")
            meta = [z["metadata"] for z in files]
            ids = np.concatenate([z["curve_id"] for z in files], axis=1)
            raw = np.concatenate([z["flux_native_W_m2"] for z in files], axis=1)
            norm = np.concatenate([z["normalization_native_W_m2"] for z in files], axis=1)
            if (raw.shape != (len(groups), 21, 512) or not np.isfinite(raw).all() or
                    np.any(raw <= 0) or not np.array_equal(np.median(raw, axis=2), norm)):
                raise ValueError(f"Invalid native panel in {name}")
            for i, key in enumerate(groups):
                if key in seen:
                    raise ValueError(f"Repeated group {key}")
                seen.add(key)
                rows = [json.loads(m[i]) for m in meta]
                base = rows[0]
                for r in rows:
                    if (r["group_id"] != key or r["partition"] != split or
                            r["observation"]["phase_zero"] != "t0_supconj" or
                            r["neighborhood_id"] != base["neighborhood_id"] or
                            r["driver_parameters"] != base["driver_parameters"]):
                        raise ValueError(f"Physical settings differ for {key}")
                if any(r["parent_V_curve_id"] != ids[i, 0] for r in rows[1:]):
                    raise ValueError(f"Different reference V curve for {key}")
                yield dict(group_id=key, neighborhood_id=base["neighborhood_id"], partition=split,
                           phase=GRID.copy(), passbands=bands.copy(), curve_ids=ids[i].tolist(),
                           flux_native_W_m2=raw[i].copy(), normalization_native_W_m2=norm[i].copy(),
                           metadata_by_batch=dict(zip(BATCHES, rows)))
    if len(seen) != SPLITS[split]:
        raise ValueError(f"Incomplete {split} split")


def verify():
    groups, curves, roles = set(), set(), {}
    for split in SPLITS:
        for row in panels(split):
            key = row["group_id"]
            near = row["neighborhood_id"]
            if key in groups or roles.setdefault(near, split) != split:
                raise ValueError(f"Repeated group or cross-split neighborhood for {key}")
            groups.add(key)
            for cid in row["curve_ids"]:
                if cid in curves:
                    raise ValueError(f"Repeated curve {cid}")
                curves.add(cid)
    print(f"Verified {len(groups):,} paired settings and {len(curves):,} unique native curves.")


if __name__ == "__main__":
    verify()
