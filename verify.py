"""Verify the release's file checksums and the contents of each native curve."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
import struct
from collections import Counter, defaultdict
from pathlib import Path

from load_corpus import BUNDLE, PARTITIONS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def array_hash(values):
    return hashlib.sha256(struct.pack(f"<{len(values)}d", *values)).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit(root, *, checksums=True, schema_check=False):
    files = 0
    if checksums:
        for line in (root / "SHA256SUMS").read_text().splitlines():
            wanted, name = line.split("  ", 1)
            require(file_hash(root / name) == wanted, name)
            files += 1
    validator = None
    if schema_check:
        from jsonschema import Draft202012Validator
        schema = json.loads((root / "schema/curve.schema.json").read_text())
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)

    manifest_dir = root / "manifests"
    meta = json.loads((root / "metadata/sources.json").read_text())
    summary = json.loads((root / "inventory/summary.json").read_text())
    groups = {r["group_id"]: r for r in read_jsonl(manifest_dir / "groups.jsonl.gz")}
    with gzip.open(manifest_dir / "curves.csv.gz", "rt", newline="") as stream:
        index = {r["curve_id"]: r for r in csv.DictReader(stream)}
    replay = json.loads((root / "replay/results.json").read_text())
    comparisons = {entry["curve_id"]:entry for entry in replay["rows"]}
    require(len(comparisons)==replay["n_replayed"], "replay count")
    seen, partitions, by_group, counts = set(), Counter(), Counter(), Counter()
    coverage = Counter()
    for partition in PARTITIONS:
        for shard in sorted((root / "records" / partition).glob("*.jsonl.gz")):
            for number, row in enumerate(read_jsonl(shard), 1):
                uid = row["curve_id"]
                if validator:
                    validator.validate(row)
                spec, grid, p, split = row["observation"], row["phase_grid"], row["inputs"], row["split"]
                x, y, idx = row["phase"], row["flux"], index[uid]
                require(uid not in seen and idx["shard"] == shard.relative_to(root).as_posix()
                        and int(idx["line"]) == number, ("index", uid))
                seen.add(uid)
                require(2 <= len(x) == len(y) == grid["n_samples"] and
                        all(map(math.isfinite, x)) and all(v > 0 and math.isfinite(v) for v in y), ("arrays", uid))
                require(array_hash(x) == row["phase_sha256"] and array_hash(y) == row["flux_sha256"], ("hash", uid))
                if uid in comparisons:
                    result = comparisons[uid]
                    require(result["original_flux_sha256"] == row["flux_sha256"] and
                            result["n_samples"] == len(y) and result["exact"] ==
                            (result["replay_flux_sha256"] == row["flux_sha256"]), ("replay hash",uid))
                steps = [b-a for a, b in zip(x,x[1:])]
                step = statistics.median(steps)
                regular = min(steps)>0 and max(abs(v-step) for v in steps)<2e-11
                repeat = abs(x[-1]-x[0]-1)<2e-11
                circular = sorted((v-x[0]) % 1 for v in x)
                distinct = 1 + sum(b-a>2e-11 for a,b in zip(circular,circular[1:]))
                if distinct>1 and circular[0]+1-circular[-1]<2e-11:
                    distinct -= 1
                full = regular and abs(step*distinct-1)<2e-10 and distinct==len(x)-int(repeat)
                require((len(set(x)),distinct,regular,repeat,full)==(grid["n_distinct_coordinate_values"],
                        grid["distinct_orbital_phases"],grid["uniform"],grid["repeated_orbital_endpoint"],grid["full_uniform_cycle"]),("grid", uid))
                require(grid["endpoint_abs_flux_difference"] == (abs(y[-1]-y[0]) if repeat else None), ("endpoint", uid))
                source = meta[row["metadata_ref"]]
                require((root/row["factory_settings_ref"]).is_file() and row["replay_ready"] == (not row["unknown"]), ("provenance", uid))
                if row["replay_ready"]:
                    require(source["generator_commit"] and all(source["table_sha256"].values()), ("source", uid))
                    mesh = spec["triangles_common_envelope"] if p["geometry"]=="contact" else spec["triangles_per_star"]
                    require(mesh is not None and mesh>0, ("mesh",uid))
                require(partition == split["partition"] == groups[split["group_id"]]["partition"]
                        and split["sealed"] == (partition=="sealed_test")
                        and split["training_allowed"] == (partition=="train"), ("group",uid))
                require(row["fft_grid_ready"] == full and row["fft_ready"] == (full and row["replay_ready"])
                        and row["fft_training_ready"] == (row["fft_ready"] and partition=="train"), ("fft",uid))
                for flag in ("replay_ready","fft_grid_ready","fft_ready","fft_training_ready"):
                    counts[flag] += row[flag]
                partitions[partition] += 1
                by_group[split["group_id"]] += 1
                coverage[(p["geometry"],p["donor"] or "",p["primary"]["atmosphere"],
                          p["secondary"]["atmosphere"] or "unknown",spec["passband"],partition)] += 1
    require(seen == set(index) and sum(partitions.values())==summary["counts"]["targets"], "curve index coverage")
    require(partitions == summary["partitions"] and all(counts[k]==summary["counts"][k] for k in counts), "published counts")
    require(by_group=={gid:r["n_curves"] for gid,r in groups.items()}, "group counts")
    require(all("sealed_test" not in g["protected_roles"] or g["partition"]=="sealed_test" for g in groups.values()), "sealed groups")
    with (root/"inventory/coverage.csv").open(newline="") as stream:
        tab = {tuple(r[k] for k in ("geometry","donor","atmosphere_primary","atmosphere_secondary","passband","partition")):
               int(r["unique_curves"]) for r in csv.DictReader(stream)}
    require(coverage == tab, "coverage table")
    source_owners = set()
    historical = defaultdict(set)
    n_members, joint = 0, Counter()
    for entry in read_jsonl(manifest_dir/"source-memberships.jsonl.gz"):
        uid = entry["curve_id"]
        require(uid in seen, ("source membership",uid))
        if (entry["source"],entry["source_id"]) == (index[uid]["source"],index[uid]["source_id"]):
            source_owners.add(uid)
        if entry["source"]=="github-joint-training":
            joint[entry["original_fields"]["parent_source"]] += 1
        historical[uid].add(entry["original_split"])
        n_members += 1
    require(source_owners==seen and joint=={"hot-wide":2400,"m31":1200},"original source mapping")
    aggregates = 0
    for entry in read_jsonl(manifest_dir/"aggregate-memberships.jsonl.gz"):
        require(entry["curve_id"] in seen and entry["array_match_count"]>=1, "aggregate alias")
        historical[entry["curve_id"]].add(entry["original_label"])
        aggregates += 1
    # These labels are original held-out data, including fresh validation and native real-system anchors.
    held = {"final","real","test","independent","blind","holdout","preset","confirm","fresh","blind_ui","blind_short",
            "blind_test","blind_boundary","blind_contact","blind_path","axis_test","pair_test","joint_wide","joint_local",
            "angle_slice","inclination_slice","angle_between","inclination_between","three_slider","eight_slider","boundary",
            "enriched","faces","grazing","track","path","historical"}
    require(all(index[uid]["partition"]=="sealed_test" for uid,labels in historical.items() if held & labels), "original held-out membership")
    refusal_ids = set()
    for entry in read_jsonl(root/"refusals/native-attempts.jsonl.gz"):
        require("flux" not in entry and "phase" not in entry and entry["refusal_id"] not in refusal_ids, "refusal isolation")
        refusal_ids.add(entry["refusal_id"])
    require(len(refusal_ids)==summary["globally_unique_native_refusal_records"] and refusal_ids.isdisjoint(seen), "refusal count")
    for result in comparisons.values():
        require(result["curve_id"] in seen and result["hashes"]==meta[result["source"]]["table_sha256"], "replay source")
    return dict(bundle_files_verified=files,curve_rows_verified=len(seen),phase_and_flux_arrays_verified=2*len(seen),
                partitions=dict(partitions),protected_groups_verified=len(by_group),original_source_memberships=n_members,
                aggregate_success_memberships=aggregates,native_refusal_records=len(refusal_ids),joint_hot_matches=dict(joint),
                validated_against_json_schema=schema_check)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--root", type=Path, default=BUNDLE)
    args.add_argument("--schema", action="store_true", help="Also validate every row with the optional jsonschema package")
    opts = args.parse_args()
    print(json.dumps(audit(opts.root, schema_check=opts.schema), indent=2))
