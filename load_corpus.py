"""Stream native PHOEBE v1.1.0 records, with the unmodified v1.0.0 corpus included."""
import csv
import gzip
import json
from itertools import islice
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent
PARTITIONS = ("train", "development", "diagnostic", "sealed_test")


def iter_curves(partition="train", *, replay_ready=True, fft_only=False, expansion_only=False,
                include_supplementary=False, root=BUNDLE):
    """Select one protected partition. All archived phase and flux samples are preserved."""
    if partition not in PARTITIONS:
        raise ValueError(f"Choose one of {PARTITIONS}")
    root = Path(root)
    folders = [] if expansion_only else [root / "base/v1.0.0/records" / partition]
    folders.append(root / "expansion/records" / partition)
    if include_supplementary:
        folders.append(root / "expansion/supplementary/records" / partition)
    for folder in folders:
        for shard in sorted(folder.glob("*.jsonl.gz")):
            with gzip.open(shard, "rt") as stream:
                for line in stream:
                    row = json.loads(line)
                    if row["split"]["partition"] != partition:
                        raise ValueError(f"Unexpected partition in {shard}")
                    if replay_ready and not row["replay_ready"]:
                        continue
                    if fft_only and not row["fft_ready"]:
                        continue
                    yield row


def _indexed(curve_id, partition, root, field):
    if partition not in PARTITIONS:
        raise ValueError(f"Choose one of {PARTITIONS}")
    root = Path(root)
    with gzip.open(root / "manifests/curves.csv.gz", "rt", newline="") as stream:
        for entry in csv.DictReader(stream):
            if entry["curve_id"] != curve_id or entry["partition"] != partition:
                continue
            if not entry[field]:
                raise KeyError(f"No {field} stored for {curve_id}")
            with gzip.open(root / entry[field], "rt") as records:
                result = json.loads(next(islice(records, int(entry["line"]) - 1, None)))
            if result["curve_id"] != curve_id:
                raise ValueError("Index and shard disagree")
            return result
    raise KeyError(f"No matching curve in {partition}")


def get_curve(curve_id, *, partition="train", root=BUNDLE):
    """Retrieve one row from the named partition, including supplementary successes."""
    return _indexed(curve_id, partition, root, "shard")


def get_fft(curve_id, *, partition="train", root=BUNDLE):
    """Read the stored complex spectrum for an expansion curve from its protected partition."""
    return _indexed(curve_id, partition, root, "fft_shard")


def metadata_for(row, *, root=BUNDLE):
    """Resolve the row's generator, tables and code provenance across both corpus versions."""
    registry = row.get("source_registry_ref", "base/v1.0.0/metadata/sources.json")
    with (Path(root) / registry).open() as stream:
        return json.load(stream)[row["metadata_ref"]]
