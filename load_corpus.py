"""Read the versioned native PHOEBE corpus using the Python standard library."""
import csv
import gzip
import json
from itertools import islice
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent
PARTITIONS = ("train", "development", "diagnostic", "sealed_test")


def iter_curves(partition="train", *, replay_ready=True, fft_only=False, root=BUNDLE):
    """Stream one protected partition, preserving every stored phase and flux value.

    The default yields replay-ready training examples. Pass replay_ready=False to
    include incomplete rows. fft_only=True selects the release's fft_ready flag.
    Sealed evaluation requires an explicit partition="sealed_test".
    """
    if partition not in PARTITIONS:
        raise ValueError(f"Choose one of {PARTITIONS}")
    shards = sorted((Path(root) / "records" / partition).glob("*.jsonl.gz"))
    if not shards:
        raise FileNotFoundError(f"No shards found for {partition} in {root}")
    for shard in shards:
        with gzip.open(shard, "rt", encoding="utf-8") as records:
            for line in records:
                row = json.loads(line)
                if row["split"]["partition"] != partition:
                    raise ValueError(f"Unexpected partition in {shard}")
                if replay_ready and not row["replay_ready"]:
                    continue
                if fft_only and not row["fft_ready"]:
                    continue
                yield row


def get_curve(curve_id, *, partition="train", root=BUNDLE):
    """Look up one curve by ID within a specified partition, including incomplete rows."""
    if partition not in PARTITIONS:
        raise ValueError(f"Choose one of {PARTITIONS}")
    root = Path(root)
    with gzip.open(root / "manifests" / "curves.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for entry in csv.DictReader(stream):
            if entry["curve_id"] == curve_id and entry["partition"] == partition:
                with gzip.open(root / entry["shard"], "rt", encoding="utf-8") as records:
                    row = json.loads(next(islice(records, int(entry["line"]) - 1, None)))
                if row["curve_id"] != curve_id or row["split"]["partition"] != partition:
                    raise ValueError("Curve index does not match its record")
                return row
    raise KeyError(f"No matching curve in {partition}")
